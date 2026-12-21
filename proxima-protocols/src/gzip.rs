//! RFC 1952 gzip members over RFC 1951 deflate as a sans-IO
//! [`ByteStreamParser`](proxima_primitives::pipe::sans_io::ByteStreamParser).

use alloc::vec;
use alloc::vec::Vec;

use crc32fast::{Hasher, hash};
use miniz_oxide::inflate::TINFLStatus;
use miniz_oxide::inflate::core::DecompressorOxide;
use miniz_oxide::inflate::core::decompress;
use miniz_oxide::inflate::core::inflate_flags::TINFL_FLAG_HAS_MORE_INPUT;
use proxima_primitives::pipe::sans_io::{ByteStreamParser, Outcome};
use thiserror::Error;

const WINDOW_BYTES: usize = 32 * 1024;
const FHCRC: u8 = 0x02;
const FEXTRA: u8 = 0x04;
const FNAME: u8 = 0x08;
const FCOMMENT: u8 = 0x10;
const RESERVED_FLAGS: u8 = 0xe0;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GzipError {
    #[error("bad gzip magic at offset {offset}")]
    Magic { offset: usize },
    #[error("unsupported gzip compression method {method} at offset {offset}")]
    Method { method: u8, offset: usize },
    #[error("reserved gzip flags {flags:#04x} at offset {offset}")]
    ReservedFlags { flags: u8, offset: usize },
    #[error("gzip header crc mismatch at offset {offset}")]
    HeaderCrc { offset: usize },
    #[error(
        "gzip crc32 mismatch: expected {expected:#010x}, got {actual:#010x} at offset {offset}"
    )]
    Crc32 {
        expected: u32,
        actual: u32,
        offset: usize,
    },
    #[error("gzip isize mismatch: expected {expected}, got {actual} at offset {offset}")]
    Isize {
        expected: u32,
        actual: u32,
        offset: usize,
    },
    #[error("truncated gzip input at offset {offset}")]
    Truncated { offset: usize },
    #[error("deflate status {status:?} at offset {offset}")]
    Deflate { status: TINFLStatus, offset: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Header,
    Body,
    Trailer,
}

/// Decompresses one or more concatenated gzip members into chunks
/// borrowed from its fixed 32 KiB output window.
///
/// ```
/// use proxima_primitives::pipe::sans_io::drive_to_completion;
/// use proxima_protocols::gzip::GzipDecoder;
///
/// let compressed: &[u8] = include_bytes!("../tests/fixtures/pg_catalog_head.csv.gz");
/// let expected: &[u8] = include_bytes!("../tests/fixtures/pg_catalog_head.csv");
/// let mut decoder = GzipDecoder::new();
/// let mut output = Vec::new();
/// drive_to_completion(&mut decoder, compressed.chunks(1024), |chunk| {
///     output.extend_from_slice(chunk);
/// })
/// .expect("inflate");
/// assert_eq!(output, expected);
/// ```
pub struct GzipDecoder {
    input: Vec<u8>,
    pos: usize,
    stream_pos: usize,
    state: State,
    decompressor: DecompressorOxide,
    window: Vec<u8>,
    out_pos: usize,
    member_crc: Hasher,
    member_size: u32,
    members: usize,
}

impl Default for GzipDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl GzipDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            input: Vec::new(),
            pos: 0,
            stream_pos: 0,
            state: State::Header,
            decompressor: DecompressorOxide::new(),
            window: vec![0; WINDOW_BYTES],
            out_pos: 0,
            member_crc: Hasher::new(),
            member_size: 0,
            members: 0,
        }
    }

    fn advance(&mut self, count: usize) {
        self.pos += count;
        self.stream_pos += count;
    }

    fn drive(&mut self) -> Result<Option<(usize, usize)>, GzipError> {
        loop {
            let ready = match self.state {
                State::Header => self.poll_header()?,
                State::Trailer => self.poll_trailer()?,
                State::Body => {
                    if let Some(range) = self.poll_body()? {
                        return Ok(Some(range));
                    }
                    self.state != State::Body
                }
            };
            if !ready {
                return Ok(None);
            }
        }
    }

    fn poll_header(&mut self) -> Result<bool, GzipError> {
        let Some(header_len) = Self::parse_header(&self.input[self.pos..], self.stream_pos)? else {
            return Ok(false);
        };
        self.advance(header_len);
        self.decompressor = DecompressorOxide::new();
        self.out_pos = 0;
        self.member_crc = Hasher::new();
        self.member_size = 0;
        self.state = State::Body;
        Ok(true)
    }

    fn poll_body(&mut self) -> Result<Option<(usize, usize)>, GzipError> {
        let start = self.out_pos;
        let (status, consumed, produced) = self.step_inflate();
        self.record_output(start, consumed, produced);
        let event = (produced > 0).then_some((start, start + produced));
        match status {
            TINFLStatus::Done => {
                self.state = State::Trailer;
                Ok(event)
            }
            TINFLStatus::HasMoreOutput | TINFLStatus::NeedsMoreInput => {
                self.body_progress(status, produced, event)
            }
            other => Err(GzipError::Deflate {
                status: other,
                offset: self.stream_pos,
            }),
        }
    }

    fn step_inflate(&mut self) -> (TINFLStatus, usize, usize) {
        let start = self.out_pos;
        decompress(
            &mut self.decompressor,
            &self.input[self.pos..],
            &mut self.window,
            start,
            TINFL_FLAG_HAS_MORE_INPUT,
        )
    }

    fn record_output(&mut self, start: usize, consumed: usize, produced: usize) {
        self.pos += consumed;
        self.stream_pos += consumed;
        if produced == 0 {
            return;
        }
        self.member_crc
            .update(&self.window[start..start + produced]);
        // produced is at most WINDOW_BYTES (32 KiB), so the cast is exact
        #[allow(clippy::cast_possible_truncation)]
        let produced_u32 = produced as u32;
        self.member_size = self.member_size.wrapping_add(produced_u32);
        self.out_pos = (start + produced) % WINDOW_BYTES;
    }

    fn body_progress(
        &self,
        status: TINFLStatus,
        produced: usize,
        event: Option<(usize, usize)>,
    ) -> Result<Option<(usize, usize)>, GzipError> {
        if produced > 0 {
            return Ok(event);
        }
        if status == TINFLStatus::NeedsMoreInput {
            return Ok(None);
        }
        Err(GzipError::Deflate {
            status,
            offset: self.stream_pos,
        })
    }

    fn poll_trailer(&mut self) -> Result<bool, GzipError> {
        let trailer = &self.input[self.pos..];
        if trailer.len() < 8 {
            return Ok(false);
        }
        let expected_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
        let expected_isize = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
        let actual_crc = self.member_crc.clone().finalize();
        self.check_crc(expected_crc, actual_crc)?;
        self.check_isize(expected_isize)?;
        self.advance(8);
        self.members += 1;
        self.state = State::Header;
        Ok(true)
    }

    fn check_crc(&self, expected: u32, actual: u32) -> Result<(), GzipError> {
        if actual == expected {
            return Ok(());
        }
        Err(GzipError::Crc32 {
            expected,
            actual,
            offset: self.stream_pos,
        })
    }

    fn check_isize(&self, expected: u32) -> Result<(), GzipError> {
        if self.member_size == expected {
            return Ok(());
        }
        Err(GzipError::Isize {
            expected,
            actual: self.member_size,
            offset: self.stream_pos,
        })
    }

    fn parse_header(input: &[u8], base: usize) -> Result<Option<usize>, GzipError> {
        if input.len() < 10 {
            return Ok(None);
        }
        Self::check_prefix(input, base)?;
        let flags = input[3];
        let Some(offset) = Self::skip_header_extras(input, flags, 10) else {
            return Ok(None);
        };
        Self::check_header_crc(input, flags, offset, base)
    }

    fn check_prefix(input: &[u8], base: usize) -> Result<(), GzipError> {
        if input[0] != 0x1f || input[1] != 0x8b {
            return Err(GzipError::Magic { offset: base });
        }
        if input[2] != 8 {
            return Err(GzipError::Method {
                method: input[2],
                offset: base + 2,
            });
        }
        let flags = input[3];
        if flags & RESERVED_FLAGS != 0 {
            return Err(GzipError::ReservedFlags {
                flags,
                offset: base + 3,
            });
        }
        Ok(())
    }

    fn skip_header_extras(input: &[u8], flags: u8, mut offset: usize) -> Option<usize> {
        if flags & FEXTRA != 0 {
            offset = Self::skip_extra(input, offset)?;
        }
        for flag in [FNAME, FCOMMENT] {
            if flags & flag != 0 {
                offset = skip_zero_terminated(input, offset)?;
            }
        }
        Some(offset)
    }

    fn skip_extra(input: &[u8], offset: usize) -> Option<usize> {
        if input.len() < offset + 2 {
            return None;
        }
        let xlen = usize::from(u16::from_le_bytes([input[offset], input[offset + 1]]));
        let end = offset + 2 + xlen;
        if input.len() < end {
            return None;
        }
        Some(end)
    }

    fn check_header_crc(
        input: &[u8],
        flags: u8,
        offset: usize,
        base: usize,
    ) -> Result<Option<usize>, GzipError> {
        if flags & FHCRC == 0 {
            return Ok(Some(offset));
        }
        if input.len() < offset + 2 {
            return Ok(None);
        }
        if !header_crc_matches(input, offset) {
            return Err(GzipError::HeaderCrc {
                offset: base + offset,
            });
        }
        Ok(Some(offset + 2))
    }
}

fn header_crc_matches(input: &[u8], offset: usize) -> bool {
    let stored = u16::from_le_bytes([input[offset], input[offset + 1]]);
    let computed = (hash(&input[..offset]) & 0xffff) as u16;
    computed == stored
}

fn skip_zero_terminated(input: &[u8], offset: usize) -> Option<usize> {
    let rest = input.get(offset..)?;
    let index = rest.iter().position(|byte| *byte == 0)?;
    Some(offset + index + 1)
}

impl ByteStreamParser for GzipDecoder {
    type Event<'a>
        = &'a [u8]
    where
        Self: 'a;
    type Error = GzipError;

    fn feed(&mut self, bytes: &[u8]) {
        if self.pos > 0 {
            self.input.drain(..self.pos);
            self.pos = 0;
        }
        self.input.extend_from_slice(bytes);
    }

    fn poll(&mut self) -> Result<Outcome<Self::Event<'_>>, GzipError> {
        let Some((start, end)) = self.drive()? else {
            return Ok(Outcome::NeedMore);
        };
        Ok(Outcome::Event(&self.window[start..end]))
    }

    fn finish(&self) -> Result<(), GzipError> {
        if self.members > 0 && self.state == State::Header && self.pos == self.input.len() {
            Ok(())
        } else {
            Err(GzipError::Truncated {
                offset: self.stream_pos,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_primitives::pipe::sans_io::drive_to_completion;

    const GZ: &[u8] = include_bytes!("../tests/fixtures/pg_catalog_head.csv.gz");
    const CSV: &[u8] = include_bytes!("../tests/fixtures/pg_catalog_head.csv");

    fn drain(decoder: &mut GzipDecoder, output: &mut Vec<u8>) -> Result<(), GzipError> {
        loop {
            match decoder.poll()? {
                Outcome::NeedMore => return Ok(()),
                Outcome::Event(chunk) => output.extend_from_slice(chunk),
            }
        }
    }

    fn flagged_header() -> Vec<u8> {
        let mut header = vec![0x1f, 0x8b, 8, 0x16];
        header.extend_from_slice(&GZ[4..10]);
        header.extend_from_slice(&[4, 0]);
        header.extend_from_slice(b"xtra");
        header.extend_from_slice(b"comment\0");
        let crc = (hash(&header) & 0xffff) as u16;
        header.extend_from_slice(&crc.to_le_bytes());
        header
    }

    #[test]
    fn gzip_fixture_inflates_to_the_csv_fixture_bytes() {
        let mut decoder = GzipDecoder::new();
        let mut output = Vec::new();
        drive_to_completion(&mut decoder, [GZ], |chunk| {
            output.extend_from_slice(chunk);
        })
        .expect("fixture inflates");
        assert_eq!(output, CSV, "inflated bytes equal the csv fixture");
        decoder.finish().expect("finish at member boundary");
    }

    #[test]
    fn gzip_one_byte_feeds_inflate_the_same_bytes() {
        let mut decoder = GzipDecoder::new();
        let mut output = Vec::new();
        for byte in GZ.chunks(1) {
            decoder.feed(byte);
            drain(&mut decoder, &mut output).expect("one-byte feed inflates");
        }
        decoder.finish().expect("finish at member boundary");
        assert_eq!(output, CSV, "one-byte feeds inflate the same bytes");
    }

    #[test]
    fn gzip_two_concatenated_members_inflate_in_order() {
        let mut both = Vec::new();
        both.extend_from_slice(GZ);
        both.extend_from_slice(GZ);
        let mut decoder = GzipDecoder::new();
        decoder.feed(&both);
        let mut output = Vec::new();
        drain(&mut decoder, &mut output).expect("both members inflate");
        decoder.finish().expect("finish after two members");
        let mut expected = Vec::new();
        expected.extend_from_slice(CSV);
        expected.extend_from_slice(CSV);
        assert_eq!(output, expected, "two members inflate in order");
    }

    #[test]
    fn gzip_flipped_crc32_byte_errors_naming_crc32() {
        let mut corrupted = GZ.to_vec();
        let crc_index = corrupted.len() - 8;
        corrupted[crc_index] ^= 0xff;
        let mut decoder = GzipDecoder::new();
        decoder.feed(&corrupted);
        let mut output = Vec::new();
        let outcome = drain(&mut decoder, &mut output);
        let error = outcome.expect_err("flipped crc32 byte errors");
        assert!(
            matches!(&error, GzipError::Crc32 { .. }),
            "error names crc32 mismatch, got {error:?}"
        );
        assert!(
            error.to_string().contains("crc32"),
            "message names crc32: {error}"
        );
    }

    #[test]
    fn gzip_truncated_member_fails_finish() {
        let truncated = &GZ[..GZ.len() - 8];
        let mut decoder = GzipDecoder::new();
        decoder.feed(truncated);
        let mut output = Vec::new();
        drain(&mut decoder, &mut output).expect("body drains before truncation");
        let error = decoder.finish().expect_err("dropped trailer fails finish");
        assert!(
            matches!(&error, GzipError::Truncated { .. }),
            "finish error names truncated input, got {error:?}"
        );
    }

    #[test]
    fn gzip_fextra_fcomment_fhcrc_header_inflates() {
        let mut member = flagged_header();
        member.extend_from_slice(&GZ[30..]);
        let mut decoder = GzipDecoder::new();
        let mut output = Vec::new();
        drive_to_completion(&mut decoder, [member.as_slice()], |chunk| {
            output.extend_from_slice(chunk);
        })
        .expect("flagged header member inflates");
        assert_eq!(output, CSV, "flagged header inflates same csv");
        decoder.finish().expect("flagged header finishes");
    }

    #[test]
    fn gzip_wrong_header_crc_errors() {
        let mut header = flagged_header();
        let last = header.len() - 1;
        header[last] ^= 0xff;
        let mut member = header;
        member.extend_from_slice(&GZ[30..]);
        let mut decoder = GzipDecoder::new();
        decoder.feed(&member);
        let mut output = Vec::new();
        let error = drain(&mut decoder, &mut output).expect_err("wrong header crc errors");
        assert!(
            matches!(&error, GzipError::HeaderCrc { .. }),
            "header crc error names header crc, got {error:?}"
        );
    }

    #[test]
    fn gzip_reserved_flag_bit_errors() {
        let mut corrupted = GZ.to_vec();
        corrupted[3] |= 0x20;
        let mut decoder = GzipDecoder::new();
        decoder.feed(&corrupted);
        let mut output = Vec::new();
        let error = drain(&mut decoder, &mut output).expect_err("reserved flag bit errors");
        assert!(
            matches!(&error, GzipError::ReservedFlags { .. }),
            "reserved flag error names flags, got {error:?}"
        );
    }

    #[test]
    fn gzip_bad_magic_errors() {
        let mut corrupted = GZ.to_vec();
        corrupted[0] = 0x00;
        let mut decoder = GzipDecoder::new();
        decoder.feed(&corrupted);
        let mut output = Vec::new();
        let error = drain(&mut decoder, &mut output).expect_err("bad magic errors");
        assert_eq!(
            error,
            GzipError::Magic { offset: 0 },
            "magic error names offset zero"
        );
    }

    #[test]
    fn gzip_method_other_than_deflate_errors() {
        let mut corrupted = GZ.to_vec();
        corrupted[2] = 9;
        let mut decoder = GzipDecoder::new();
        decoder.feed(&corrupted);
        let mut output = Vec::new();
        let error = drain(&mut decoder, &mut output).expect_err("non deflate method errors");
        assert_eq!(
            error,
            GzipError::Method {
                method: 9,
                offset: 2
            },
            "method error names method and offset"
        );
    }

    #[test]
    fn gzip_isize_mismatch_errors() {
        let mut corrupted = GZ.to_vec();
        let isize_index = corrupted.len() - 1;
        corrupted[isize_index] ^= 0xff;
        let mut decoder = GzipDecoder::new();
        decoder.feed(&corrupted);
        let mut output = Vec::new();
        let error = drain(&mut decoder, &mut output).expect_err("changed isize errors");
        assert!(
            matches!(&error, GzipError::Isize { .. }),
            "changed isize names isize, got {error:?}"
        );
    }

    #[test]
    fn gzip_trailing_bytes_after_member_fail_finish() {
        let mut with_trailing = GZ.to_vec();
        with_trailing.extend_from_slice(&[0xff, 0xff, 0xff]);
        let mut decoder = GzipDecoder::new();
        decoder.feed(&with_trailing);
        let mut output = Vec::new();
        drain(&mut decoder, &mut output).expect("member before trailing drains");
        let error = decoder.finish().expect_err("trailing bytes fail finish");
        assert!(
            matches!(&error, GzipError::Truncated { .. }),
            "trailing bytes finish error is truncated, got {error:?}"
        );
    }

    #[test]
    fn gzip_crc32_error_repeats_on_the_next_poll() {
        let mut corrupted = GZ.to_vec();
        let crc_index = corrupted.len() - 8;
        corrupted[crc_index] ^= 0xff;
        let mut decoder = GzipDecoder::new();
        decoder.feed(&corrupted);
        let mut output = Vec::new();
        let error = drain(&mut decoder, &mut output)
            .expect_err("flipped crc32 trailer fails the first drain");
        assert_eq!(
            decoder.poll().err(),
            Some(error),
            "crc32 trailer error repeats unchanged on the next poll"
        );
    }

    #[test]
    fn gzip_isize_error_repeats_on_the_next_poll() {
        let mut corrupted = GZ.to_vec();
        let isize_index = corrupted.len() - 1;
        corrupted[isize_index] ^= 0xff;
        let mut decoder = GzipDecoder::new();
        decoder.feed(&corrupted);
        let mut output = Vec::new();
        let error = drain(&mut decoder, &mut output)
            .expect_err("flipped isize trailer fails the first drain");
        assert_eq!(
            decoder.poll().err(),
            Some(error),
            "isize trailer error repeats unchanged on the next poll"
        );
    }
}
