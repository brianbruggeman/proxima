//! RFC 4180 CSV records as a sans-IO [`FrameCodec`].

use alloc::borrow::Cow;
use alloc::vec::Vec;

use proxima_codec::{FrameCodec, FrameLimits};
use thiserror::Error;

/// Errors from [`CsvRecordCodec`], [`last_record`] and [`fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CsvError {
    #[error("incomplete csv record")]
    Incomplete,
    #[error("declared frame size {len} exceeds max_frame_bytes")]
    FrameTooLarge { len: usize },
    #[error("unclosed quote at offset {offset}")]
    UnclosedQuote { offset: usize },
    #[error("quote in unquoted field at offset {offset}")]
    QuoteInUnquotedField { offset: usize },
}

/// CSV record framer — zero-copy like `DelimiterCodec`: `parse_frame`
/// returns the raw record (quotes intact, terminator excluded) plus the
/// bytes consumed through the CRLF or LF that ends it outside quotes.
///
/// ```
/// use proxima_codec::FrameCodec;
/// use proxima_protocols::csv::{CsvRecordCodec, fields};
///
/// let codec = CsvRecordCodec::default();
/// let wire = b"63,Text,1993-04-01,\"The Number \"\"e\"\"\",en,Unknown,Mathematics; Mathematical constants,QA,Historical Fiction; Category: Mathematics\r\nnext";
/// let (record, consumed) = codec.parse_frame(wire).expect("parse");
/// assert_eq!(record, b"63,Text,1993-04-01,\"The Number \"\"e\"\"\",en,Unknown,Mathematics; Mathematical constants,QA,Historical Fiction; Category: Mathematics");
/// assert_eq!(consumed, record.len() + 2);
/// let title = fields(record, b',').nth(3).expect("field 4").expect("field parses");
/// assert_eq!(title.as_ref(), b"The Number \"e\"");
/// # Ok::<(), proxima_protocols::csv::CsvError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvRecordCodec {
    delimiter: u8,
    limits: FrameLimits,
}

impl Default for CsvRecordCodec {
    fn default() -> Self {
        Self {
            delimiter: b',',
            limits: FrameLimits::default(),
        }
    }
}

impl CsvRecordCodec {
    #[must_use]
    pub const fn new(delimiter: u8, limits: FrameLimits) -> Self {
        Self { delimiter, limits }
    }

    #[must_use]
    pub const fn delimiter(self) -> u8 {
        self.delimiter
    }

    #[must_use]
    pub const fn limits(self) -> FrameLimits {
        self.limits
    }
}

impl FrameCodec for CsvRecordCodec {
    type Frame<'a> = &'a [u8];
    type Error = CsvError;

    fn parse_frame<'a>(&self, buf: &'a [u8]) -> Result<(&'a [u8], usize), CsvError> {
        let mut in_quotes = false;
        let mut at_field_start = true;
        let mut offset = 0;
        while offset < buf.len() {
            let byte = buf[offset];
            if in_quotes {
                if byte == b'"' {
                    if offset + 1 < buf.len() && buf[offset + 1] == b'"' {
                        offset += 2;
                        continue;
                    }
                    in_quotes = false;
                }
                offset += 1;
                continue;
            }
            if byte == b'\n' {
                let end = if offset > 0 && buf[offset - 1] == b'\r' {
                    offset - 1
                } else {
                    offset
                };
                return Ok((&buf[..end], offset + 1));
            }
            if byte == b'\r' {
                if offset + 1 == buf.len() {
                    break;
                }
                if buf[offset + 1] == b'\n' {
                    return Ok((&buf[..offset], offset + 2));
                }
                at_field_start = false;
                offset += 1;
                continue;
            }
            if byte == self.delimiter {
                at_field_start = true;
            } else if byte == b'"' {
                if !at_field_start {
                    return Err(CsvError::QuoteInUnquotedField { offset });
                }
                in_quotes = true;
                at_field_start = false;
            } else {
                at_field_start = false;
            }
            offset += 1;
        }
        if buf.len() > self.limits.max_frame_bytes {
            return Err(CsvError::FrameTooLarge { len: buf.len() });
        }
        Err(CsvError::Incomplete)
    }

    fn encode_frame(&self, frame: &&[u8], dest: &mut Vec<u8>) -> Result<(), CsvError> {
        dest.extend_from_slice(frame);
        dest.extend_from_slice(b"\r\n");
        Ok(())
    }
}

/// Validates the unterminated final record left after the last
/// [`CsvRecordCodec::parse_frame`]. `None` for an empty tail; an open
/// quote names the byte offset where it began.
pub fn last_record(buf: &[u8]) -> Result<Option<&[u8]>, CsvError> {
    if buf.is_empty() {
        return Ok(None);
    }
    let mut in_quotes = false;
    let mut at_field_start = true;
    let mut quote_open = 0;
    let mut offset = 0;
    while offset < buf.len() {
        let byte = buf[offset];
        if in_quotes {
            if byte == b'"' {
                if offset + 1 < buf.len() && buf[offset + 1] == b'"' {
                    offset += 2;
                    continue;
                }
                in_quotes = false;
            }
            offset += 1;
            continue;
        }
        if byte == b',' {
            at_field_start = true;
        } else if byte == b'"' {
            if !at_field_start {
                return Err(CsvError::QuoteInUnquotedField { offset });
            }
            in_quotes = true;
            at_field_start = false;
            quote_open = offset;
        } else {
            at_field_start = false;
        }
        offset += 1;
    }
    if in_quotes {
        return Err(CsvError::UnclosedQuote { offset: quote_open });
    }
    Ok(Some(buf))
}

/// Splits one raw record into its fields. A field borrows unless it holds
/// a doubled quote; quoted fields keep CR, LF and delimiters verbatim.
pub fn fields(
    record: &[u8],
    delimiter: u8,
) -> impl Iterator<Item = Result<Cow<'_, [u8]>, CsvError>> {
    Fields {
        record,
        delimiter,
        pos: 0,
        done: false,
    }
}

struct Fields<'a> {
    record: &'a [u8],
    delimiter: u8,
    pos: usize,
    done: bool,
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<Cow<'a, [u8]>, CsvError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let start = self.pos;
        if start >= self.record.len() {
            self.done = true;
            return Some(Ok(Cow::Borrowed(&self.record[start..start])));
        }
        if self.record[start] == b'"' {
            let mut offset = start + 1;
            let content_start = offset;
            let mut copied = content_start;
            let mut owned: Option<Vec<u8>> = None;
            let content_end;
            loop {
                if offset >= self.record.len() {
                    return Some(Err(CsvError::UnclosedQuote { offset: start }));
                }
                if self.record[offset] == b'"' {
                    if offset + 1 < self.record.len() && self.record[offset + 1] == b'"' {
                        if owned.is_none() {
                            owned = Some(Vec::with_capacity(self.record.len()));
                        }
                        if let Some(buf) = owned.as_mut() {
                            buf.extend_from_slice(&self.record[copied..offset]);
                            buf.push(b'"');
                        }
                        offset += 2;
                        copied = offset;
                        continue;
                    }
                    content_end = offset;
                    offset += 1;
                    break;
                }
                offset += 1;
            }
            if let Some(buf) = owned.as_mut() {
                buf.extend_from_slice(&self.record[copied..content_end]);
            }
            if offset < self.record.len() && self.record[offset] == self.delimiter {
                self.pos = offset + 1;
            } else if offset >= self.record.len() {
                self.pos = offset;
                self.done = true;
            } else {
                let rest_start = offset;
                while offset < self.record.len() && self.record[offset] != self.delimiter {
                    offset += 1;
                }
                if owned.is_none() {
                    owned = Some(self.record[content_start..content_end].to_vec());
                }
                if let Some(buf) = owned.as_mut() {
                    buf.extend_from_slice(&self.record[rest_start..offset]);
                }
                if offset < self.record.len() {
                    offset += 1;
                }
                self.pos = offset;
            }
            return Some(Ok(match owned {
                Some(buf) => Cow::Owned(buf),
                None => Cow::Borrowed(&self.record[content_start..content_end]),
            }));
        }
        let mut offset = start;
        while offset < self.record.len() && self.record[offset] != self.delimiter {
            if self.record[offset] == b'"' {
                return Some(Err(CsvError::QuoteInUnquotedField { offset }));
            }
            offset += 1;
        }
        let field = &self.record[start..offset];
        if offset < self.record.len() {
            self.pos = offset + 1;
        } else {
            self.pos = offset;
            self.done = true;
        }
        Some(Ok(Cow::Borrowed(field)))
    }
}

#[cfg(feature = "csv-frame-pipe")]
impl crate::codec_pipe::OwnFrame for CsvRecordCodec {
    type Source = bytes::Bytes;
    type Owned = bytes::Bytes;

    fn own_frame(source: &bytes::Bytes, frame: &&[u8]) -> bytes::Bytes {
        use proxima_codec::ShareBuf;
        source.share(frame)
    }
}

#[cfg(feature = "csv-frame-pipe")]
impl crate::codec_pipe::Incomplete for CsvError {
    fn is_incomplete(&self) -> bool {
        matches!(self, CsvError::Incomplete)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use core::future::Future;

    #[cfg(feature = "csv-frame-pipe")]
    use bytes::Bytes;
    #[cfg(feature = "csv-frame-pipe")]
    use proxima_primitives::pipe::Pipe;

    #[cfg(feature = "csv-frame-pipe")]
    use crate::codec_pipe::FrameCodecPipe;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/pg_catalog_head.csv");

    fn block_on<Fut: Future>(future: Fut) -> Fut::Output {
        let mut pinned = core::pin::pin!(future);
        let mut context = core::task::Context::from_waker(core::task::Waker::noop());
        loop {
            if let core::task::Poll::Ready(output) = pinned.as_mut().poll(&mut context) {
                return output;
            }
        }
    }

    fn fixture_records() -> Vec<&'static [u8]> {
        let codec = CsvRecordCodec::default();
        let mut rest = FIXTURE;
        let mut records = Vec::new();
        while !rest.is_empty() {
            let (record, consumed) = codec.parse_frame(rest).expect("fixture record parses");
            records.push(record);
            rest = &rest[consumed..];
        }
        records
    }

    #[test]
    fn csv_fixture_frames_sixty_four_records_ending_at_record_sixty_three() {
        let codec = CsvRecordCodec::default();
        let mut offset = 0;
        let mut records = Vec::new();
        loop {
            match codec.parse_frame(&FIXTURE[offset..]) {
                Ok((record, consumed)) => {
                    records.push(record);
                    offset += consumed;
                }
                Err(CsvError::Incomplete) => break,
                Err(other) => panic!("unexpected csv error: {other:?}"),
            }
        }
        assert_eq!(records.len(), 64, "fixture holds 64 records");
        assert_eq!(offset, FIXTURE.len(), "all fixture bytes are consumed");
        let first_field = fields(records[63], b',')
            .next()
            .expect("first field")
            .expect("field parses");
        assert_eq!(first_field.as_ref(), b"63", "last record starts at 63");
    }

    #[test]
    fn csv_record_two_title_keeps_its_embedded_crlf() {
        let records = fixture_records();
        let title = fields(records[2], b',')
            .nth(3)
            .expect("field 4")
            .expect("field parses");
        assert_eq!(
            title.as_ref(),
            b"The United States Bill of Rights\r\nThe Ten Original Amendments to the Constitution of the United States",
            "record 2 title holds its CRLF verbatim"
        );
    }

    #[test]
    fn csv_record_sixty_three_title_unescapes_doubled_quotes() {
        let records = fixture_records();
        let mut iter = fields(records[63], b',');
        let first = iter.next().expect("field 1").expect("field parses");
        assert!(matches!(first, Cow::Borrowed(_)), "field 1 borrows");
        assert_eq!(first.as_ref(), b"63");
        let title = iter.nth(2).expect("field 4").expect("field parses");
        assert!(
            matches!(title, Cow::Owned(_)),
            "doubled quote forces owned title"
        );
        assert_eq!(title.as_ref(), b"The Number \"e\"");
    }

    #[test]
    fn csv_record_split_mid_quote_is_incomplete_until_the_rest_arrives() {
        let records = fixture_records();
        let record_two = records[2];
        let embedded = record_two
            .windows(2)
            .position(|pair| pair == b"\r\n")
            .expect("record 2 holds an embedded CRLF");
        let codec = CsvRecordCodec::default();
        assert_eq!(
            codec.parse_frame(&record_two[..embedded + 1]),
            Err(CsvError::Incomplete),
            "cut inside the quoted CRLF is incomplete"
        );
        let mut buf = record_two.to_vec();
        buf.extend_from_slice(b"\r\n");
        buf.extend_from_slice(records[3]);
        let (parsed, consumed) = codec.parse_frame(&buf).expect("record 2 parses");
        assert_eq!(parsed, record_two);
        assert_eq!(consumed, record_two.len() + 2);
    }

    #[test]
    fn csv_last_record_without_terminator_comes_back_at_end_of_input() {
        let records = fixture_records();
        let start = records[0].len() + 2;
        let record_one = records[1];
        assert_eq!(
            &FIXTURE[start..start + record_one.len()],
            record_one,
            "record 1 sits after the header's CRLF"
        );
        assert_eq!(
            last_record(&FIXTURE[start..start + record_one.len()]),
            Ok(Some(record_one))
        );
        assert_eq!(last_record(b""), Ok(None));
    }

    #[test]
    fn csv_unclosed_quote_at_end_of_input_names_its_offset() {
        assert_eq!(
            last_record(b"1,\"unclosed"),
            Err(CsvError::UnclosedQuote { offset: 2 }),
            "offset names the opening quote"
        );
    }

    #[test]
    fn csv_quote_inside_unquoted_field_errors() {
        let record = b"1,ab\"cd,3";
        let mut iter = fields(record, b',');
        let first = iter.next().expect("field 1").expect("field parses");
        assert_eq!(first.as_ref(), b"1");
        assert_eq!(
            iter.next(),
            Some(Err(CsvError::QuoteInUnquotedField { offset: 4 })),
            "offset names the quote inside field 2"
        );
        let codec = CsvRecordCodec::default();
        assert_eq!(
            codec.parse_frame(b"1,ab\"cd,3\r\n"),
            Err(CsvError::QuoteInUnquotedField { offset: 4 })
        );
    }

    #[test]
    fn csv_encode_frame_then_parse_frame_round_trips_record_two() {
        let records = fixture_records();
        let record_two = records[2];
        let codec = CsvRecordCodec::default();
        let mut wire = Vec::new();
        codec.encode_frame(&record_two, &mut wire).expect("encode");
        let (parsed, consumed) = codec.parse_frame(&wire).expect("parse");
        assert_eq!(parsed, record_two);
        assert_eq!(consumed, record_two.len() + 2);
    }

    #[cfg(feature = "csv-frame-pipe")]
    #[test]
    fn csv_frame_codec_pipe_returns_owned_record_and_consumed() {
        let records = fixture_records();
        let pipe = FrameCodecPipe::new(CsvRecordCodec::default());
        let outcome =
            block_on(Pipe::call(&pipe, Bytes::from_static(FIXTURE))).expect("pipe call succeeds");
        let (record, consumed) = outcome.expect("complete record");
        assert_eq!(record.as_ref(), records[0]);
        assert_eq!(consumed, records[0].len() + 2);

        let embedded = records[2]
            .windows(2)
            .position(|pair| pair == b"\r\n")
            .expect("record 2 holds an embedded CRLF");
        let split = Bytes::copy_from_slice(&records[2][..embedded + 1]);
        let partial = block_on(Pipe::call(&pipe, split)).expect("pipe call succeeds");
        assert!(partial.is_none(), "split record returns none");
    }
}
