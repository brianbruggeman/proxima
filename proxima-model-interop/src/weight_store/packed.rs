//! Immutable packed weights. The graph supplies the codec on every load.
//! A private local cache is an optimization. I/O errors leave binding usable.
use super::*;
use conflaguration::Settings;
use proxima_primitives::pipe::Pipe;
use xxhash_rust::xxh3::xxh3_128_with_seed;

pub(super) const EXTENSION: &str = "packed";
const TRAILER: usize = size_of::<u128>();
const KEY_BYTES: usize = size_of::<u128>();
const MAP_SETTING: &str = "PROXIMA_SERVING_MAP_AFFINE_WEIGHTS";

/// Packed bytes backed by a private buffer or an immutable weight-store entry.
pub struct PackedBytes(Storage);

enum Storage {
    Owned { storage: Vec<u8>, start: usize },
    Mapped {
        mapping: std::sync::Arc<PackedMapping>,
        #[cfg(all(unix, any(feature = "gpu", test)))]
        released: core::sync::atomic::AtomicBool,
    },
}

struct PackedMapping {
    bytes: memmap2::Mmap,
    #[cfg(all(unix, any(feature = "gpu", test)))]
    source: Option<(PathBuf, u64, u64)>,
}

impl core::ops::Deref for PackedMapping {
    type Target = memmap2::Mmap;
    fn deref(&self) -> &Self::Target {
        &self.bytes
    }
}

#[cfg(all(unix, any(feature = "gpu", test)))]
impl PackedMapping {
    // Keep speculative pages out of the long-lived device binding. Bound
    // transient views and descriptors by loader concurrency, even for a
    // store containing thousands of matrices. A miss is demand-paged.
    fn read_ahead(&self) -> Option<()> {
        use std::os::unix::fs::OpenOptionsExt;
        let (path, device, inode) = self.source.as_ref()?;
        let file = File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .ok()?;
        let id = FileIdentity::of(&file).ok()?;
        if (id.device, id.inode, id.length) != (*device, *inode, self.len() as u64) {
            return None;
        }
        // SAFETY: the live mapping pins this exact immutable inode. Atomic
        // replacement or unlink after fstat cannot redirect the open handle.
        let view = unsafe { memmap2::Mmap::map(&file) }.ok()?;
        view.advise(memmap2::Advice::WillNeed).ok()
    }
}

// Concurrent bindings of the same immutable inode must expose the same
// address to no-copy drivers. Only synchronize publication after validation.
// The table holds no pages alive, and replacement creates a distinct inode.
#[cfg(unix)]
fn share_mapping(id: Option<FileIdentity>, key: u128, mapping: PackedMapping) -> std::sync::Arc<PackedMapping> {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex, Weak};
    type LiveMaps = BTreeMap<(u64, u64, u128), Weak<PackedMapping>>;
    static LIVE: Mutex<LiveMaps> = Mutex::new(BTreeMap::new());
    let Some(id) = id else { return Arc::new(mapping) };
    let mut live = LIVE.lock().unwrap_or_else(|error| error.into_inner());
    let identity = (id.device, id.inode, key);
    if let Some(existing) = live.get(&identity).and_then(Weak::upgrade) {
        return existing;
    }
    // Sweep at capacity growth boundaries, never on the decode path.
    if live.len().is_power_of_two() {
        live.retain(|_, weak| weak.strong_count() != 0);
    }
    let shared = Arc::new(mapping);
    live.insert(identity, Arc::downgrade(&shared));
    shared
}

impl From<Vec<u8>> for PackedBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(Storage::Owned { storage: bytes, start: 0 })
    }
}

impl PackedBytes {
    /// Stream directly into a device-aligned view of one allocation. Only
    /// whole pages can use the backend's direct binding. Keep all other
    /// payloads compact and never expose padding as extra codec blocks.
    pub(crate) fn build(len: usize, fill: impl FnOnce(&mut Vec<u8>)) -> Self {
        Self::build_aligned(len, device_alignment(), fill)
    }

    fn build_aligned(len: usize, alignment: usize, fill: impl FnOnce(&mut Vec<u8>)) -> Self {
        let direct = alignment > 1 && len != 0 && len.is_multiple_of(alignment);
        let slack = if direct { alignment - 1 } else { 0 };
        let mut storage = Vec::<u8>::with_capacity(len + slack);
        let start = if direct { storage.as_ptr().align_offset(alignment) } else { 0 };
        storage.resize(start, 0);
        fill(&mut storage);
        assert_eq!(storage.len(), start + len);
        Self(Storage::Owned { storage, start })
    }

    /// The payload, excluding cache metadata.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            Storage::Owned { storage, start } => &storage[*start..],
            Storage::Mapped { mapping, .. } => &mapping[..mapping.len() - TRAILER],
        }
    }

    /// Release clean pages without changing the lifetime of the backing file.
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn release_pages(&self) -> Result<(), crate::InteropError> {
        if let Storage::Mapped { mapping, #[cfg(unix)] released } = &self.0 {
            // Shared mappings can still serve another slot. Only reclaim an
            // exclusive, validated, file-backed payload at a request boundary.
            if std::sync::Arc::strong_count(mapping) != 1 {
                return Ok(());
            }
            #[cfg(all(feature = "gpu", target_os = "macos"))]
            {
                // Darwin's DONTNEED is advisory. Invalidate clean file pages
                // while retaining the mapping address for the next binding.
                // SAFETY: the whole mapping starts at a page boundary, stays
                // borrowed here, and was opened read-only on an immutable file.
                let status = unsafe {
                    libc::msync(
                        mapping.as_ptr().cast_mut().cast(),
                        mapping.len(),
                        libc::MS_SYNC | libc::MS_INVALIDATE,
                    )
                };
                if status != 0 {
                    return Err(crate::InteropError::SidecarIo(std::io::Error::last_os_error()));
                }
            }
            #[cfg(not(all(feature = "gpu", target_os = "macos")))]
            crate::memory_reclaim::release_mapping(mapping)?;
            #[cfg(unix)]
            released.store(true, core::sync::atomic::Ordering::Release);
        }
        Ok(())
    }

    /// Consume one successful eviction. A queued hint must not prolong a
    /// mapping's lifetime or prefetch a replacement inode.
    #[cfg(all(unix, any(feature = "gpu", test)))]
    fn released_mapping(&self) -> Option<std::sync::Weak<PackedMapping>> {
        let Storage::Mapped { mapping, released } = &self.0 else { return None };
        released.swap(false, core::sync::atomic::Ordering::AcqRel)
            .then(|| std::sync::Arc::downgrade(mapping))
    }

    /// Let the existing loader pool overlap immutable page reads with the
    /// next plan build. Failed advice always falls back to demand paging.
    #[cfg(all(unix, feature = "gpu"))]
    pub(crate) fn prefetch_released(&self) -> usize {
        let Some(weak) = self.released_mapping() else { return 0 };
        let Ok(pool) = crate::loader::prefault_pool() else { return 0 };
        drop(pool.spawn(move || {
            if let Some(mapping) = weak.upgrade() {
                let _ = mapping.read_ahead();
            }
            Ok::<(), proxima_core::ProximaError>(())
        }));
        self.as_slice().len()
    }

    /// Whether this payload borrows pages from the weight store.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        matches!(self.0, Storage::Mapped { .. })
    }
}

impl core::ops::Deref for PackedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for PackedBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl<T: AsRef<[u8]> + ?Sized> PartialEq<T> for PackedBytes {
    fn eq(&self, rhs: &T) -> bool {
        self.as_slice() == rhs.as_ref()
    }
}

impl core::fmt::Debug for PackedBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PackedBytes")
            .field("len", &self.len())
            .field("mapped", &self.is_mapped())
            .finish()
    }
}

pub(crate) struct PackedStore<'a> {
    sources: &'a [crate::CheckpointMapping],
    dir: PathBuf,
    budget: u64,
    admitted: core::cell::Cell<u64>,
    age: Duration,
    pub(crate) read_ahead: Option<usize>,
}

impl<'a> PackedStore<'a> {
    pub(crate) fn configured() -> Option<Self> {
        if std::env::var_os(MAP_SETTING)?.is_empty() {
            return None;
        }
        let settings = crate::ServingSettings::from_env().ok()?;
        if !settings.map_affine_weights {
            return None;
        }
        Some(Self {
            sources: &[],
            dir: settings.weight_store_dir()?,
            budget: settings.weight_store_budget_bytes,
            admitted: core::cell::Cell::new(0),
            age: Duration::from_secs(settings.weight_store_torn_age_secs),
            read_ahead: settings.weight_store_read_ahead,
        })
    }

    /// Only bypass whole-file read-ahead when the store can cover the directory.
    pub(crate) fn attach(&mut self, sources: &'a [crate::CheckpointMapping], len: usize) -> bool {
        if len as u64 <= self.budget {
            self.sources = sources;
        }
        !self.sources.is_empty()
    }

    /// Identify a plane by its checked span in an open mapping. A copied
    /// plane, a missing file identity or a partial overlap requires hashing
    /// the bytes instead. No pathname is reopened.
    fn span(&self, bytes: &[u8]) -> Option<(&memmap2::Mmap, FileIdentity, usize)> {
        self.sources.iter().find_map(|source| {
            let all = source.file_mapping()?;
            let start = bytes.as_ptr().addr().checked_sub(all.as_ptr().addr())?;
            all.get(start..start.checked_add(bytes.len())?)?;
            let id = source.identity()?;
            (id.length == all.len() as u64).then_some((all, id, start))
        })
    }

    /// The small index points into the content-addressed store. Both files
    /// retain the normal length and checksum checks. A miss can still reuse
    /// a payload published by an earlier content-only loader.
    pub(crate) fn resolve(
        &self,
        mut hash: Xxh3,
        planes: [&[u8]; 3],
        content: impl FnOnce() -> u128,
    ) -> u128 {
        hash.update(b"mapped-plane-spans-v1");
        for plane in planes {
            let Some((_, id, offset)) = self.span(plane) else { return content() };
            hash.update(&store_key(&[], &id, &[], device_alignment()).to_le_bytes());
            hash.update(&offset.to_le_bytes());
            hash.update(&plane.len().to_le_bytes());
        }
        let index = hash.digest128();
        if self.admit(KEY_BYTES).is_none() {
            return content();
        }
        if let Some(key) = self.read_index(index) {
            return key;
        }
        // On a cold miss the hash consumes these exact planes. Read ahead
        // here so a hit never asks the OS for pages of the source payload.
        #[cfg(unix)]
        for plane in planes {
            if let Some((mapping, _, offset)) = self.span(plane) {
                let _ = mapping.advise_range(memmap2::Advice::WillNeed, offset, plane.len());
            }
        }
        let key = content();
        let mut record = [0; KEY_BYTES + TRAILER];
        record[..KEY_BYTES].copy_from_slice(&key.to_le_bytes());
        record[KEY_BYTES..].copy_from_slice(&Self::checksum(index, &key.to_le_bytes()));
        let _ = publish_entry(&self.dir, index, &record, self.budget, self.age, EXTENSION);
        key
    }

    fn checksum(key: u128, bytes: &[u8]) -> [u8; TRAILER] {
        let seed = (key as u64) ^ ((key >> u64::BITS) as u64);
        xxh3_128_with_seed(bytes, seed).to_le_bytes()
    }

    // Open once. Refresh eviction time on the verified inode even if a
    // concurrent publisher replaces the path while validation is running.
    fn open_entry(path: &Path, total: usize) -> Option<File> {
        let file = if cfg!(windows) {
            // Windows requires write access to update the timestamp.
            File::options().read(true).write(true).open(path).or_else(|_| File::open(path))
        } else {
            File::open(path)
        }.ok()?;
        (file.metadata().ok()?.len() == total as u64).then_some(file)
    }

    // The fixed record is consumed immediately. Only payloads need a
    // mapping whose lifetime extends through model execution.
    fn read_index(&self, index: u128) -> Option<u128> {
        use std::io::Read;
        let path = store_path(&self.dir, index).with_extension(EXTENSION);
        let mut record = [0; KEY_BYTES + TRAILER];
        let mut file = Self::open_entry(&path, record.len())?;
        file.read_exact(&mut record).ok()?;
        let (bytes, trailer) = record.split_at(KEY_BYTES);
        if trailer != Self::checksum(index, bytes) {
            return None;
        }
        let _ = file.set_modified(SystemTime::now());
        Some(u128::from_le_bytes(bytes.try_into().ok()?))
    }

    fn read(&self, key: u128, len: usize) -> Option<PackedBytes> {
        let path = store_path(&self.dir, key).with_extension(EXTENSION);
        Self::read_path(path, key, len)
    }

    /// Only the path and expected identity cross the worker boundary.
    /// Dropping a pending request cannot outlive a borrowed source plane.
    pub(crate) fn start_read(
        &self,
        key: u128,
        len: usize,
    ) -> Option<std::sync::mpsc::Receiver<Option<PackedBytes>>> {
        let pool = crate::loader::prefault_pool().ok()?;
        let path = store_path(&self.dir, key).with_extension(EXTENSION);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        drop(pool.spawn(move || {
            let _ = sender.send(Self::read_path(path, key, len));
            Ok::<(), proxima_core::ProximaError>(())
        }));
        Some(receiver)
    }

    fn read_path(path: PathBuf, key: u128, len: usize) -> Option<PackedBytes> {
        let total = len.checked_add(TRAILER)?;
        let file = Self::open_entry(&path, total)?;
        // SAFETY: publish_entry replaces files by atomic rename and eviction
        // only unlinks them. No writer mutates an already published inode.
        let mapping = unsafe { memmap2::Mmap::map(&file) }.ok()?;
        #[cfg(unix)]
        if len > size_of::<u128>() {
            let _ = mapping.advise(memmap2::Advice::WillNeed);
        }
        if mapping.len() != total || mapping[len..] != Self::checksum(key, &mapping[..len]) {
            return None;
        }
        let _ = file.set_modified(SystemTime::now());
        #[cfg(unix)]
        let id = FileIdentity::of(&file).ok();
        let mapping = PackedMapping {
            bytes: mapping,
            #[cfg(all(unix, any(feature = "gpu", test)))]
            source: id.map(|id| (path, id.device, id.inode)),
        };
        #[cfg(unix)]
        let mapping = share_mapping(id, key, mapping);
        #[cfg(not(unix))]
        let mapping = std::sync::Arc::new(mapping);
        Some(PackedBytes(Storage::Mapped {
            mapping,
            #[cfg(all(unix, any(feature = "gpu", test)))]
            released: core::sync::atomic::AtomicBool::new(false),
        }))
    }

    pub(crate) fn publish(&self, key: u128, mut bytes: Vec<u8>) -> PackedBytes {
        let len = bytes.len();
        let digest = Self::checksum(key, &bytes);
        bytes.extend_from_slice(&digest);
        let result = publish_entry(&self.dir, key, &bytes, self.budget, self.age, EXTENSION);
        emit_weight_store_publish(key, len, result.is_ok());
        if result.is_ok()
            && let Some(mapped) = self.read(key, len)
        {
            return mapped;
        }
        bytes.truncate(len);
        bytes.into()
    }

    /// A dependent graph shares the same disk budget as its bound inputs.
    /// Count only file-backed payloads, including their integrity trailers.
    pub(crate) fn account_for<'b>(&self, prior: impl Iterator<Item = &'b PackedBytes>) {
        for bytes in prior.filter(|bytes| bytes.is_mapped()) {
            if self.admit(bytes.len()).is_none()
                || (!self.sources.is_empty() && self.admit(size_of::<u128>()).is_none())
            {
                self.admitted.set(self.budget);
                break;
            }
        }
    }

    /// Reserve the same entries on every traversal, counting hits and misses
    /// alike. Later shards must not churn the earlier ones out of the store.
    pub(crate) fn admit(&self, len: usize) -> Option<usize> {
        let total = len.checked_add(TRAILER)?;
        let next = self.admitted.get().checked_add(u64::try_from(total).ok()?)?;
        if next > self.budget {
            return None;
        }
        self.admitted.set(next);
        Some(total)
    }
}

impl Pipe for PackedStore<'_> {
    type In = (u128, usize);
    type Out = Option<PackedBytes>;
    type Err = core::convert::Infallible;

    async fn call(&self, (key, len): Self::In) -> Result<Self::Out, Self::Err> {
        let bytes = self.read(key, len);
        if bytes.is_some() {
            emit_weight_store_hit(key, len);
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_primitives::driver::block_on;

    #[cfg(unix)]
    #[test]
    fn live_packed_mappings_share_pages_until_atomic_replacement() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("entry");
        let next = dir.path().join("next");
        let key = 42;
        let write = |path: &Path, data: &[u8]| {
            fs::write(path, [data, &PackedStore::checksum(key, data)].concat())
        };
        write(&path, b"first")?;
        let read = || PackedStore::read_path(path.clone(), key, 5).expect("valid entry");
        let first = read();
        let other = read();
        assert_eq!(first.as_ptr(), other.as_ptr());
        assert!(PackedStore::read_path(path.clone(), key + 1, 5).is_none());
        write(&next, b"later")?;
        fs::rename(next, &path)?;
        let replaced = read();
        assert_eq!(&*first, b"first");
        assert_eq!(&*replaced, b"later");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn mapped_plane_keys_require_the_same_file_span_and_layout() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("source");
        fs::write(&path, b"abcdefgh")?;
        let mappings = [crate::CheckpointMapping::open_file(&path)?];
        let mut store = PackedStore {
            sources: &[],
            dir: dir.path().to_owned(),
            budget: 4096,
            admitted: core::cell::Cell::new(0),
            age: Duration::ZERO,
            read_ahead: None,
        };
        let bytes = mappings[0].bytes();
        assert!(store.attach(&mappings, bytes.len()));
        let planes = [&bytes[..2], &bytes[2..4], &bytes[4..]];
        assert_eq!(store.resolve(Xxh3::new(), planes, || 17), 17);
        assert_eq!(store.resolve(Xxh3::new(), planes, || 18), 17);
        let index = fs::read_dir(dir.path())?.flatten().map(|entry| entry.path())
            .find(|p| p.extension().is_some_and(|ext| ext == EXTENSION)).unwrap();
        let epoch = SystemTime::UNIX_EPOCH;
        File::options().write(true).open(&index)?.set_modified(epoch)?;
        assert_eq!(store.resolve(Xxh3::new(), planes, || unreachable!()), 17);
        assert!(index.metadata()?.modified()? > epoch);
        let record = fs::read(&index)?;
        for len in [0, KEY_BYTES, record.len() - 1] {
            fs::write(&index, &record[..len])?;
            assert_eq!(store.resolve(Xxh3::new(), planes, || 17), 17);
            assert_eq!(fs::read(&index)?, record);
        }
        let mut oversized = record;
        oversized.push(0);
        fs::write(&index, oversized)?;
        assert_eq!(store.resolve(Xxh3::new(), planes, || 18), 18);
        fs::write(index, [0; KEY_BYTES + TRAILER])?;
        assert_eq!(store.resolve(Xxh3::new(), planes, || 19), 19);
        assert_eq!(store.resolve(Xxh3::new(), [planes[1], planes[0], planes[2]], || 20), 20);
        let mut layout = Xxh3::new();
        layout.update(b"another packing");
        assert_eq!(store.resolve(layout, planes, || 21), 21);
        let copied = [b"ab".as_slice(), planes[1], planes[2]];
        assert_eq!(store.resolve(Xxh3::new(), copied, || 22), 22);
        assert_eq!(store.resolve(Xxh3::new(), copied, || 23), 23);
        let replacement = dir.path().join("replacement");
        fs::write(&replacement, b"ABCDEFGH")?;
        fs::rename(replacement, &path)?;
        let new_source = [crate::CheckpointMapping::open_file(&path)?];
        let bytes = new_source[0].bytes();
        let new_planes = [&bytes[..2], &bytes[2..4], &bytes[4..]];
        let new_store = PackedStore { sources: &new_source, ..store };
        assert_eq!(new_store.resolve(Xxh3::new(), new_planes, || 24), 24);
        Ok(())
    }

    #[test]
    fn aligned_stream_exposes_only_complete_payload() {
        const ALIGN: usize = 4096;
        for len in [0, ALIGN - 1, ALIGN, 3 * ALIGN] {
            let mut first = core::ptr::null();
            let packed = PackedBytes::build_aligned(len, ALIGN, |out| {
                first = out.as_ptr().wrapping_add(out.len());
                out.extend((0..len).map(|i| i as u8));
            });
            assert_eq!(first, packed.as_ptr());
            assert!(packed.iter().copied().eq((0..len).map(|i| i as u8)));
            if len >= ALIGN {
                assert_eq!(packed.as_ptr().align_offset(ALIGN), 0);
            }
        }
    }

    #[test]
    fn mapped_payload_survives_replacement_and_rejects_damage() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let store = PackedStore {
            sources: &[],
            dir: dir.path().to_owned(),
            budget: 1024,
            admitted: core::cell::Cell::new(0),
            age: Duration::from_secs(60),
            read_ahead: None,
        };
        let key = 17;
        let data = b"input";
        let hit = || block_on(store.call((key, data.len()))).unwrap();
        assert!(hit().is_none());
        let first = store.publish(key, data.to_vec());
        assert!(first.is_mapped());
        #[cfg(unix)]
        {
            assert!(first.released_mapping().is_none());
            let shared = hit().unwrap();
            first.release_pages().unwrap();
            assert!(first.released_mapping().is_none());
            drop(shared);
        }
        first.release_pages().unwrap();
        #[cfg(unix)]
        {
            let hint = first.released_mapping().unwrap();
            assert_eq!(hint.upgrade().unwrap().read_ahead(), Some(()));
            assert_eq!(hint.upgrade().unwrap().as_ptr(), first.as_slice().as_ptr());
            assert!(first.released_mapping().is_none());
        }
        assert_eq!(first.as_slice(), data);
        assert_eq!(hit().as_deref(), Some(data.as_slice()));
        let pending = store.start_read(key, data.len()).unwrap();
        assert_eq!(pending.recv().unwrap().as_deref(), Some(data.as_slice()));
        assert!(store.read(key, data.len() - 1).is_none());
        let path = store_path(&store.dir, key).with_extension(EXTENSION);
        let epoch = SystemTime::UNIX_EPOCH;
        File::options().write(true).open(&path)?.set_modified(epoch)?;
        assert!(store.read(key, data.len() - 1).is_none());
        assert_eq!(path.metadata()?.modified()?, epoch);
        assert_eq!(hit().as_deref(), Some(data.as_slice()));
        assert!(path.metadata()?.modified()? > epoch);
        let mut damaged = fs::read(&path)?;
        damaged[0] ^= 1;
        fs::remove_file(&path)?;
        fs::write(&path, &damaged)?;
        #[cfg(unix)]
        if let Storage::Mapped { mapping, .. } = &first.0 {
            assert_eq!(mapping.read_ahead(), None, "same length, different inode");
        }
        assert!(hit().is_none());
        assert!(store.start_read(key, data.len()).unwrap().recv().unwrap().is_none());
        assert_eq!(first.as_slice(), data);
        fs::write(&path, b"short")?;
        assert!(hit().is_none());
        assert!(store.publish(key, data.to_vec()).is_mapped());
        assert_eq!(hit().as_deref(), Some(data.as_slice()));
        assert!(store.admit(usize::MAX).is_none());
        assert!(store.admit(store.budget as usize).is_none());
        Ok(())
    }

    #[test]
    fn partial_store_keeps_hits_and_skips_oversize_entries() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let first = b"first";
        let last = b"end";
        let capacity = first.len() + last.len() + 2 * TRAILER;
        for warm in [false, true] {
            let store = PackedStore {
                sources: &[],
                dir: dir.path().to_owned(),
                budget: capacity as u64,
                admitted: core::cell::Cell::new(0),
                age: Duration::ZERO,
                read_ahead: None,
            };
            for (key, data) in [(1, first.as_slice()), (2, first.as_slice()), (3, last.as_slice())] {
                if store.admit(data.len()).is_none() {
                    assert_eq!(key, 2);
                    continue;
                }
                assert_ne!(key, 2);
                let hit = block_on(store.call((key, data.len()))).unwrap();
                assert_eq!(hit.is_some(), warm);
                let bytes = hit.unwrap_or_else(|| store.publish(key, data.to_vec()));
                assert_eq!(bytes.as_slice(), data);
            }
            assert_eq!(store.admitted.get(), store.budget);
            assert!(store.admit(0).is_none());
            let mapped = store.read(1, first.len()).unwrap();
            let owned = PackedBytes::from(first.to_vec());
            let dependent = PackedStore { admitted: core::cell::Cell::new(0), ..store };
            dependent.account_for([&owned, &mapped].into_iter());
            assert_eq!(dependent.admit(first.len()), None);
            assert_eq!(dependent.admit(last.len()), Some(last.len() + TRAILER));
        }
        Ok(())
    }

    #[test]
    fn failed_publication_keeps_only_the_payload() -> std::io::Result<()> {
        let occupied = tempfile::NamedTempFile::new()?;
        let store = PackedStore {
            sources: &[],
            dir: occupied.path().to_owned(),
            budget: 1024,
            admitted: core::cell::Cell::new(0),
            age: Duration::ZERO,
            read_ahead: None,
        };
        let data = store.publish(0, b"original".to_vec());
        assert!(!data.is_mapped());
        assert_eq!(data.as_slice(), b"original");
        Ok(())
    }
}
