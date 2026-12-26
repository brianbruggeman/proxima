//! Read split GGUFs without copying payloads or building a second inference path.
//! Each immutable file occupies a page-aligned subrange of one reservation.
//! The combined directory is in memory only. Never reparse the combined view.
use memmap2::{Mmap, MmapOptions};
use proxima_gguf::{
    pipe::{ParsedGguf, parse_complete},
    value::MetadataValue,
};
use std::{collections::BTreeSet, env, fs::File, io, os::fd::AsRawFd, path::PathBuf};

fn number(header: &ParsedGguf, key: &str) -> Result<usize, String> {
    match header.metadata_value(key) {
        Some(MetadataValue::U16(value)) => Ok(usize::from(*value)),
        Some(MetadataValue::U32(value)) => usize::try_from(*value).map_err(|err| err.to_string()),
        Some(MetadataValue::I32(value)) => usize::try_from(*value).map_err(|err| err.to_string()),
        other => Err(format!("invalid {key}: {other:?}")),
    }
}

pub(crate) fn open(
    first: &std::ffi::OsStr,
    remaining: &std::ffi::OsStr,
) -> Result<(Mmap, ParsedGguf), String> {
    // SAFETY: sysconf takes a constant selector, without pointers.
    let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .map_err(|err| err.to_string())?;
    if !page.is_power_of_two() {
        return Err("invalid page size".into());
    }
    let mut total = 0usize;
    let mut files = Vec::new();
    for path in std::iter::once(PathBuf::from(first)).chain(env::split_paths(remaining)) {
        let file = File::open(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        let len = usize::try_from(file.metadata().map_err(|err| err.to_string())?.len())
            .map_err(|err| err.to_string())?;
        if len == 0 {
            return Err("empty GGUF shard".into());
        }
        files.push((file, total, len));
        total = total
            .checked_add(len)
            .and_then(|sum| sum.checked_next_multiple_of(page))
            .ok_or("mapping too large")?;
    }
    if total > isize::MAX as usize {
        return Err("mapping too large".into());
    }
    // Only reserve addresses. Every page is replaced by its read-only file
    // mapping below before use, so no swap backing is needed.
    let mut region = MmapOptions::new()
        .len(total)
        .no_reserve_swap()
        .map_anon()
        .map_err(|err| err.to_string())?;
    let base = region.as_mut_ptr();
    for (file, offset, len) in &files {
        // SAFETY: replace only disjoint page ranges fully inside our private
        // reservation, before exposing any slice. Files stay immutable throughout.
        let result = unsafe {
            libc::mmap(
                base.add(*offset).cast(),
                *len,
                libc::PROT_READ,
                libc::MAP_FIXED | libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if result == libc::MAP_FAILED {
            return Err(io::Error::last_os_error().to_string());
        }
    }
    let view = region.make_read_only().map_err(|err| err.to_string())?;
    let mut merged: Option<ParsedGguf> = None;
    for (index, (_, offset, len)) in files.iter().enumerate() {
        let mut part =
            parse_complete(&view[*offset..offset + len]).map_err(|err| format!("{err:?}"))?;
        if number(&part, "split.no")? != index || number(&part, "split.count")? != files.len() {
            return Err(format!("wrong shard order or count at {index}"));
        }
        for tensor in &part.tensors {
            part.tensor_data_range(tensor, *len as u64)
                .map_err(|err| format!("{err:?}"))?;
        }
        if let Some(directory) = merged.as_mut() {
            if part.version != directory.version
                || part.alignment != directory.alignment
                || number(&part, "split.tensors.count")?
                    != number(directory, "split.tensors.count")?
            {
                return Err("inconsistent GGUF shards".into());
            }
            let delta = (*offset as u64 + part.data_offset)
                .checked_sub(directory.data_offset)
                .ok_or("bad shard offset")?;
            if !delta.is_multiple_of(u64::from(directory.alignment)) {
                return Err("misaligned shard".into());
            }
            for tensor in &mut part.tensors {
                tensor.offset = tensor
                    .offset
                    .checked_add(delta)
                    .ok_or("bad tensor offset")?;
                directory
                    .tensor_data_range(tensor, total as u64)
                    .map_err(|err| format!("{err:?}"))?;
            }
            directory.tensors.extend(part.tensors);
        } else {
            merged = Some(part);
        }
    }
    let mut directory = merged.ok_or("no GGUF shards")?;
    let mut names = BTreeSet::new();
    for tensor in &directory.tensors {
        if !names.insert(tensor.name.as_bytes()) {
            return Err(format!("duplicate tensor {}", tensor.name));
        }
    }
    if number(&directory, "split.tensors.count")? != names.len() {
        return Err("incomplete GGUF tensor directory".into());
    }
    directory.tensor_count = names.len() as u64;
    Ok((view, directory))
}
