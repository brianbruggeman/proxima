//! RFC 1952 gzip members over RFC 1951 deflate as a sans-IO
//! [`ByteStreamParser`](proxima_primitives::pipe::sans_io::ByteStreamParser).

use alloc::vec::Vec;

use crc32fast::Hasher;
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

/// Errors from [`GzipDecoder`].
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
    window: [u8; WINDOW_BYTES],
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
            window: [0; WINDOW_BYTES],
            out_pos: 0,
            member_crc: Hasher::new(),
            member_size: 0,
            members: 0,
        }
    }

    /// Append compressed bytes without inspecting them.
    pub fn feed(&mut self, bytes: &[u8]) {
        if self.pos > 0 {
            self.input.drain(..self.pos);
            self.pos = 0;
        }
        self.input.extend_from_slice(bytes);
    }

    /// Attempt one unit of progress: prepare the next member or emit the
    /// next decompressed chunk.
    pub fn poll(&mut self) -> Result<Outcome<&[u8]>, GzipError> {
        self.poll_step()
    }

    /// `Ok(())` only at a member boundary after at least one member with
    /// every trailer checked and no fed byte unconsumed.
    pub fn finish(&self) -> Result<(), GzipError> {
        if self.members > 0 && self.state == State::Header && self.pos == self.input.len() {
            Ok(())
        } else {
            Err(GzipError::Truncated {
                offset: self.stream_pos,
            })
        }
    }

    fn advance(&mut self, count: usize) {
        self.pos += count;
        self.stream_pos += count;
    }

    fn parse_header(input: &[u8], base: usize) -> Result<Option<usize>, GzipError> {
        if input.len() < 10 {
            return Ok(None);
        }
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
        let mut offset = 10;
        if flags & FEXTRA != 0 {
            if input.len() < offset + 2 {
                return Ok(None);
            }
            let xlen = u16::from_le_bytes([input[offset], input[offset + 1]]) as usize;
            offset += 2;
            if input.len() < offset + xlen {
                return Ok(None);
            }
            offset += xlen;
        }
        if flags & FNAME != 0 {
            let Some(index) = input[offset..].iter().position(|byte| *byte == 0) else {
                return Ok(None);
            };
            offset += index + 1;
        }
        if flags & FCOMMENT != 0 {
            let Some(index) = input[offset..].iter().position(|byte| *byte == 0) else {
                return Ok(None);
            };
            offset += index + 1;
        }
        if flags & FHCRC != 0 {
            if input.len() < offset + 2 {
                return Ok(None);
            }
            let stored = u16::from_le_bytes([input[offset], input[offset + 1]]);
            let computed = (crc32fast::hash(&input[..offset]) & 0xffff) as u16;
            if computed != stored {
                return Err(GzipError::HeaderCrc {
                    offset: base + offset,
                });
            }
            offset += 2;
        }
        Ok(Some(offset))
    }

    fn poll_step(&mut self) -> Result<Outcome<&[u8]>, GzipError> {
        loop {
            match self.state {
                State::Header => {
                    let Some(header_len) =
                        Self::parse_header(&self.input[self.pos..], self.stream_pos)?
                    else {
                        return Ok(Outcome::NeedMore);
                    };
                    self.advance(header_len);
                    self.decompressor = DecompressorOxide::new();
                    self.out_pos = 0;
                    self.member_crc = Hasher::new();
                    self.member_size = 0;
                    self.state = State::Body;
                }
                State::Body => {
                    let start = self.out_pos;
                    let (status, consumed, produced) = decompress(
                        &mut self.decompressor,
                        &self.input[self.pos..],
                        &mut self.window,
                        start,
                        TINFL_FLAG_HAS_MORE_INPUT,
                    );
                    self.pos += consumed;
                    self.stream_pos += consumed;
                    if produced > 0 {
                        self.member_crc
                            .update(&self.window[start..start + produced]);
                        self.member_size = self
                            .member_size
                            .wrapping_add(u32::try_from(produced).unwrap_or(u32::MAX));
                        self.out_pos = (start + produced) % WINDOW_BYTES;
                    }
                    match status {
                        TINFLStatus::Done => {
                            self.state = State::Trailer;
                            if produced > 0 {
                                return Ok(Outcome::Event(&self.window[start..start + produced]));
                            }
                        }
                        TINFLStatus::HasMoreOutput | TINFLStatus::NeedsMoreInput => {
                            if produced > 0 {
                                return Ok(Outcome::Event(&self.window[start..start + produced]));
                            }
                            if status == TINFLStatus::NeedsMoreInput {
                                return Ok(Outcome::NeedMore);
                            }
                            return Err(GzipError::Deflate {
                                status,
                                offset: self.stream_pos,
                            });
                        }
                        other => {
                            return Err(GzipError::Deflate {
                                status: other,
                                offset: self.stream_pos,
                            });
                        }
                    }
                }
                State::Trailer => {
                    let trailer = &self.input[self.pos..];
                    if trailer.len() < 8 {
                        return Ok(Outcome::NeedMore);
                    }
                    let expected_crc =
                        u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
                    let expected_isize =
                        u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
                    let actual_crc =
                        core::mem::replace(&mut self.member_crc, Hasher::new()).finalize();
                    if actual_crc != expected_crc {
                        return Err(GzipError::Crc32 {
                            expected: expected_crc,
                            actual: actual_crc,
                            offset: self.stream_pos,
                        });
                    }
                    let actual_isize = self.member_size;
                    if actual_isize != expected_isize {
                        return Err(GzipError::Isize {
                            expected: expected_isize,
                            actual: actual_isize,
                            offset: self.stream_pos,
                        });
                    }
                    self.advance(8);
                    self.members += 1;
                    self.state = State::Header;
                }
            }
        }
    }
}

impl ByteStreamParser for GzipDecoder {
    type Event<'a>
        = &'a [u8]
    where
        Self: 'a;
    type Error = GzipError;

    fn feed(&mut self, bytes: &[u8]) {
        GzipDecoder::feed(self, bytes);
    }

    fn poll(&mut self) -> Result<Outcome<Self::Event<'_>>, GzipError> {
        GzipDecoder::poll(self)
    }

    fn finish(&self) -> Result<(), GzipError> {
        GzipDecoder::finish(self)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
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
}
