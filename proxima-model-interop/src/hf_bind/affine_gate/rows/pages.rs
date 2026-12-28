//! Bounded page hints for borrowed sparse planes. Only owned file handles
//! and offsets cross into the pool. Demand reads remain authoritative.
use super::AffineRows;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::{fs::File, os::unix::fs::FileExt, sync::Arc};

#[derive(Default)]
pub(super) struct Pages<'a> {
    mappings: Vec<&'a [u8]>,
    handles: Arc<Vec<File>>,
    // Alternate banks so first-touch reads cannot suppress lookahead.
    pending: [Arc<AtomicUsize>; 2],
}

impl<'a> AffineRows<'a> {
    pub(crate) fn attach_pages(&mut self, files: &'a [crate::CheckpointMapping]) {
        for source in files {
            #[allow(irrefutable_let_patterns)]
            if let crate::CheckpointMapping::File { file, mapping } = source
                && let Ok(handle) = file.try_clone()
            {
                self.pages.mappings.push(mapping);
                Arc::get_mut(&mut self.pages.handles)
                    .expect("exclusive during bind")
                    .push(handle);
            }
        }
    }

    pub(crate) fn reads_idle(&self, index: usize) -> bool {
        self.pages.pending[index % self.pages.pending.len()].load(Ordering::Acquire) == 0
    }

    /// Queue at most one chunk per bank. A lagging read, closed pool or unavailable
    /// residency information never changes the values returned by gather.
    pub(crate) fn prefetch_rows(
        &self,
        ids: &[i32],
        workers: usize,
        scratch: &mut Vec<usize>,
        index: usize,
    ) -> usize {
        if workers == 0 || ids.is_empty() || self.pages.mappings.is_empty() {
            return 0;
        }
        let bank = &self.pages.pending[index % self.pages.pending.len()];
        if bank
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return 0;
        }
        let _producer = Pending(Arc::clone(bank));
        let Ok(pool) = crate::loader::prefault_pool() else {
            return 0;
        };
        // SAFETY: sysconf reads a process-wide constant without pointers.
        let Ok(page) = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }) else {
            return 0;
        };
        if page == 0 {
            return 0;
        }
        scratch.clear();
        let groups = self.row_bytes / usize::from(self.layout.block_bytes);
        for &id in ids {
            let id = id as usize;
            if id >= self.rows {
                return 0;
            }
            let part = &self.parts[self.parts.partition_point(|p| p.start <= id) - 1];
            let first = (id - part.start) * groups;
            for plane in part.groups.block_parts(part.codes, first) {
                let addr = plane.as_ptr() as usize;
                let end = addr + groups * plane.len();
                scratch.extend(addr / page..end.div_ceil(page));
            }
        }
        scratch.sort_unstable();
        scratch.dedup();
        let mut jobs = Vec::new();
        for (file, bytes) in self.pages.mappings.iter().enumerate() {
            let base = bytes.as_ptr() as usize / page;
            let end = base + bytes.len().div_ceil(page);
            let selected = &scratch
                [scratch.partition_point(|p| *p < base)..scratch.partition_point(|p| *p < end)];
            if selected.is_empty() {
                continue;
            }
            // Bound the residency bitmap even for very large sharded tables.
            const BITMAP_BYTES: usize = 8192;
            let mut resident = [0u8; BITMAP_BYTES];
            let mut remaining = selected;
            while let Some(&first) = remaining.first() {
                let split = remaining.partition_point(|p| *p - first < BITMAP_BYTES);
                let (span, rest) = remaining.split_at(split);
                remaining = rest;
                let offset = (first - base) * page;
                let len = ((span[split - 1] - first + 1) * page).min(bytes.len() - offset);
                // SAFETY: the mapping remains borrowed, offset is page aligned and
                // len covers at most resident.len() pages, including a partial tail.
                let status = unsafe {
                    libc::mincore(
                        bytes[offset..].as_ptr().cast_mut().cast(),
                        len,
                        resident.as_mut_ptr().cast(),
                    )
                };
                if status != 0 {
                    continue;
                }
                for &p in span {
                    if resident[p - first] & 1 == 0 {
                        jobs.push((file, ((p - base) * page) as u64));
                    }
                }
            }
        }
        let count = jobs.len();
        if count == 0 {
            return 0;
        }
        let width = workers.min(pool.workers()).min(count);
        proxima_telemetry::info!(
            chunk = index as u64,
            missing = count as u64,
            readers = width as u64,
            "affine_page_prefetch"
        );
        let handles = Arc::clone(&self.pages.handles);
        dispatch(&pool, bank, width, jobs, move |(file, offset)| {
            let _ = handles[file].read_at(&mut [0u8], offset);
        });
        count
    }
}

fn dispatch(
    pool: &prime::os::background::ProximaBackgroundPool,
    bank: &Arc<AtomicUsize>,
    width: usize,
    jobs: Vec<(usize, u64)>,
    read: impl Fn((usize, u64)) + Send + Sync + 'static,
) {
    let batch = Arc::new((jobs, read));
    for lane in 0..width {
        let batch = Arc::clone(&batch);
        let pending = Pending::new(bank);
        drop(pool.spawn(move || {
            let _done = pending;
            for &job in batch.0.iter().skip(lane).step_by(width) {
                (batch.1)(job);
            }
            Ok::<(), proxima_core::ProximaError>(())
        }));
    }
}

struct Pending(Arc<AtomicUsize>);
impl Pending {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(counter))
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn page_lanes_overlap_and_return_before_completion() {
        use std::{sync::mpsc, time::Duration};
        let pool = crate::loader::prefault_pool().unwrap();
        if pool.workers() < 2 {
            return;
        }
        let pending = Arc::new(AtomicUsize::new(0));
        let file = tempfile::tempfile().unwrap();
        file.write_all_at(b"abcd", 0).unwrap();
        let (tx, rx) = mpsc::channel();
        let release = Arc::new(core::sync::atomic::AtomicBool::new(false));
        let gate = Arc::clone(&release);
        dispatch(
            &pool,
            &pending,
            2,
            vec![(0, 0), (0, 1), (0, 2), (0, 3)],
            move |(_, offset)| {
                let mut byte = [0];
                file.read_exact_at(&mut byte, offset).unwrap();
                tx.send(byte[0]).unwrap();
                let start = std::time::Instant::now();
                while !gate.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
            },
        );
        let mut first = [
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            rx.recv_timeout(Duration::from_secs(2)).unwrap(),
        ];
        first.sort();
        assert_eq!(&first, b"ab");
        assert_eq!(pending.load(Ordering::Acquire), 2);
        release.store(true, Ordering::Release);
        let mut last: Vec<_> = rx.iter().collect();
        last.sort();
        assert_eq!(last, b"cd");
        assert_eq!(pending.load(Ordering::Acquire), 0);
    }
}
