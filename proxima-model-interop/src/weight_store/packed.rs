//! Immutable packed weights. The graph supplies the codec on every load.
//! A private local cache is an optimization. I/O errors leave binding usable.
use super::*;
use conflaguration::Settings;
use proxima_primitives::pipe::Pipe;
use xxhash_rust::xxh3::xxh3_128_with_seed;

pub(super) const EXTENSION: &str = "packed";
const TRAILER: usize = size_of::<u128>();
const MAP_SETTING: &str = "PROXIMA_SERVING_MAP_AFFINE_WEIGHTS";

/// Packed bytes backed by a private buffer or an immutable weight-store entry.
pub struct PackedBytes(Storage);

enum Storage {
    Owned { storage: Vec<u8>, start: usize },
    Mapped(memmap2::Mmap),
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
            Storage::Mapped(bytes) => &bytes[..bytes.len() - TRAILER],
        }
    }

    /// Whether this payload borrows pages from the weight store.
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        matches!(self.0, Storage::Mapped(_))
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

pub(crate) struct PackedStore {
    dir: PathBuf,
    budget: u64,
    admitted: core::cell::Cell<u64>,
    age: Duration,
}

impl PackedStore {
    pub(crate) fn configured() -> Option<Self> {
        if std::env::var_os(MAP_SETTING)?.is_empty() {
            return None;
        }
        let settings = crate::ServingSettings::from_env().ok()?;
        if !settings.map_affine_weights {
            return None;
        }
        Some(Self {
            dir: settings.weight_store_dir()?,
            budget: settings.weight_store_budget_bytes,
            admitted: core::cell::Cell::new(0),
            age: Duration::from_secs(settings.weight_store_torn_age_secs),
        })
    }

    fn checksum(key: u128, bytes: &[u8]) -> [u8; TRAILER] {
        let seed = (key as u64) ^ ((key >> u64::BITS) as u64);
        xxh3_128_with_seed(bytes, seed).to_le_bytes()
    }

    fn read(&self, key: u128, len: usize) -> Option<PackedBytes> {
        let path = store_path(&self.dir, key).with_extension(EXTENSION);
        let file = File::open(&path).ok()?;
        let total = len.checked_add(TRAILER)?;
        if file.metadata().ok()?.len() != total as u64 {
            return None;
        }
        // SAFETY: publish_entry replaces files by atomic rename and eviction
        // only unlinks them. No writer mutates an already published inode.
        let mapping = unsafe { memmap2::Mmap::map(&file) }.ok()?;
        if mapping.len() != total || mapping[len..] != Self::checksum(key, &mapping[..len]) {
            return None;
        }
        touch(&path);
        Some(PackedBytes(Storage::Mapped(mapping)))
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
    pub(crate) fn account_for<'a>(&self, prior: impl Iterator<Item = &'a PackedBytes>) {
        for bytes in prior.filter(|bytes| bytes.is_mapped()) {
            if self.admit(bytes.len()).is_none() {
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

impl Pipe for PackedStore {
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
            dir: dir.path().to_owned(),
            budget: 1024,
            admitted: core::cell::Cell::new(0),
            age: Duration::from_secs(60),
        };
        let key = 17;
        let data = b"input";
        let hit = || block_on(store.call((key, data.len()))).unwrap();
        assert!(hit().is_none());
        let first = store.publish(key, data.to_vec());
        assert!(first.is_mapped());
        assert_eq!(first.as_slice(), data);
        assert_eq!(hit().as_deref(), Some(data.as_slice()));
        assert!(store.read(key, data.len() - 1).is_none());
        let path = store_path(&store.dir, key).with_extension(EXTENSION);
        let mut damaged = fs::read(&path)?;
        damaged[0] ^= 1;
        fs::remove_file(&path)?;
        fs::write(&path, &damaged)?;
        assert!(hit().is_none());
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
                dir: dir.path().to_owned(),
                budget: capacity as u64,
                admitted: core::cell::Cell::new(0),
                age: Duration::ZERO,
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
            dir: occupied.path().to_owned(),
            budget: 1024,
            admitted: core::cell::Cell::new(0),
            age: Duration::ZERO,
        };
        let data = store.publish(0, b"original".to_vec());
        assert!(!data.is_mapped());
        assert_eq!(data.as_slice(), b"original");
        Ok(())
    }
}
