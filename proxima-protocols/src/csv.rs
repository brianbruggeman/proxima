//! RFC 4180 CSV records as a sans-IO [`FrameCodec`].

use alloc::borrow::Cow;
use alloc::vec::Vec;

#[cfg(feature = "csv-frame-pipe")]
use bytes::Bytes;
#[cfg(feature = "csv-frame-pipe")]
use proxima_codec::ShareBuf;
use proxima_codec::{FrameCodec, FrameLimits};
use thiserror::Error;

#[cfg(feature = "csv-frame-pipe")]
use crate::codec_pipe::{Incomplete, OwnFrame};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CsvError {
    #[error("incomplete csv record")]
    Incomplete,
    #[error("csv record of {len} bytes exceeds max_frame_bytes")]
    FrameTooLarge { len: usize },
    #[error("unclosed quote at offset {offset}")]
    UnclosedQuote { offset: usize },
    #[error("quote in unquoted field at offset {offset}")]
    QuoteInUnquotedField { offset: usize },
    #[error("text after closing quote at offset {offset}")]
    TextAfterClosingQuote { offset: usize },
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

    fn scan_byte<'a>(
        &self,
        buf: &'a [u8],
        offset: &mut usize,
        at_field_start: &mut bool,
    ) -> Result<Option<(&'a [u8], usize)>, CsvError> {
        let byte = buf[*offset];
        if byte == b'"' {
            open_quote(buf, offset, at_field_start)?;
            return Ok(None);
        }
        if byte == b'\n' {
            return Ok(Some((&buf[..*offset], *offset + 1)));
        }
        if byte == b'\r' && *offset + 1 < buf.len() && buf[*offset + 1] == b'\n' {
            return Ok(Some((&buf[..*offset], *offset + 2)));
        }
        self.advance_unquoted(byte, offset, at_field_start);
        Ok(None)
    }

    fn advance_unquoted(&self, byte: u8, offset: &mut usize, at_field_start: &mut bool) {
        if byte == b'\r' {
            *at_field_start = false;
        } else {
            *at_field_start = byte == self.delimiter;
        }
        *offset += 1;
    }

    fn tail_error<'a>(&self, buf: &'a [u8]) -> Result<(&'a [u8], usize), CsvError> {
        if buf.len() > self.limits.max_frame_bytes {
            return Err(CsvError::FrameTooLarge { len: buf.len() });
        }
        Err(CsvError::Incomplete)
    }
}

impl FrameCodec for CsvRecordCodec {
    type Frame<'a> = &'a [u8];
    type Error = CsvError;

    fn parse_frame<'a>(&self, buf: &'a [u8]) -> Result<(&'a [u8], usize), CsvError> {
        let mut at_field_start = true;
        let mut offset = 0;
        while offset < buf.len() {
            if let Some(frame) = self.scan_byte(buf, &mut offset, &mut at_field_start)? {
                return Ok(frame);
            }
        }
        self.tail_error(buf)
    }

    fn encode_frame(&self, frame: &&[u8], dest: &mut Vec<u8>) -> Result<(), CsvError> {
        dest.extend_from_slice(frame);
        dest.extend_from_slice(b"\r\n");
        Ok(())
    }
}

fn skip_quoted(buf: &[u8], mut offset: usize) -> Option<usize> {
    while offset < buf.len() {
        if buf[offset] == b'"' {
            if offset + 1 < buf.len() && buf[offset + 1] == b'"' {
                offset += 2;
                continue;
            }
            return Some(offset + 1);
        }
        offset += 1;
    }
    None
}

fn open_quote(buf: &[u8], offset: &mut usize, at_field_start: &mut bool) -> Result<(), CsvError> {
    if !*at_field_start {
        return Err(CsvError::QuoteInUnquotedField { offset: *offset });
    }
    let Some(end) = skip_quoted(buf, *offset + 1) else {
        *offset = buf.len();
        return Ok(());
    };
    *offset = end;
    *at_field_start = false;
    Ok(())
}

fn open_tail_quote(
    buf: &[u8],
    offset: &mut usize,
    at_field_start: &mut bool,
) -> Result<(), CsvError> {
    if !*at_field_start {
        return Err(CsvError::QuoteInUnquotedField { offset: *offset });
    }
    let quote_open = *offset;
    let Some(end) = skip_quoted(buf, quote_open + 1) else {
        return Err(CsvError::UnclosedQuote { offset: quote_open });
    };
    *offset = end;
    *at_field_start = false;
    Ok(())
}

fn last_record_step(
    buf: &[u8],
    offset: &mut usize,
    at_field_start: &mut bool,
    delimiter: u8,
) -> Result<(), CsvError> {
    let byte = buf[*offset];
    if byte == b'"' {
        return open_tail_quote(buf, offset, at_field_start);
    }
    *at_field_start = byte == delimiter;
    *offset += 1;
    Ok(())
}

/// Validates the unterminated final record left after the last
/// [`CsvRecordCodec::parse_frame`]. `None` for an empty tail; an open
/// quote names the byte offset where it began.
///
/// # Errors
///
/// Returns [`CsvError::QuoteInUnquotedField`] for a quote inside an unquoted
/// field, and [`CsvError::UnclosedQuote`] when the tail ends inside quotes.
pub fn last_record(buf: &[u8], delimiter: u8) -> Result<Option<&[u8]>, CsvError> {
    if buf.is_empty() {
        return Ok(None);
    }
    let mut at_field_start = true;
    let mut offset = 0;
    while offset < buf.len() {
        last_record_step(buf, &mut offset, &mut at_field_start, delimiter)?;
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
        let field = if self.record[start] == b'"' {
            self.next_quoted(start)
        } else {
            self.next_bare(start)
        };
        self.done |= field.is_err();
        Some(field)
    }
}

impl<'a> Fields<'a> {
    fn next_quoted(&mut self, start: usize) -> Result<Cow<'a, [u8]>, CsvError> {
        let content_start = start + 1;
        let (content_end, end) = self.find_closing_quote(start, content_start)?;
        let owned = self.unescape_quotes(content_start, content_end);
        self.advance_quoted_field(end)?;
        Ok(match owned {
            Some(buf) => Cow::Owned(buf),
            None => Cow::Borrowed(&self.record[content_start..content_end]),
        })
    }

    fn find_closing_quote(
        &self,
        start: usize,
        mut offset: usize,
    ) -> Result<(usize, usize), CsvError> {
        while offset < self.record.len() {
            if self.record[offset] == b'"' {
                if offset + 1 < self.record.len() && self.record[offset + 1] == b'"' {
                    offset += 2;
                    continue;
                }
                return Ok((offset, offset + 1));
            }
            offset += 1;
        }
        Err(CsvError::UnclosedQuote { offset: start })
    }

    fn unescape_quotes(&self, start: usize, end: usize) -> Option<Vec<u8>> {
        let content = &self.record[start..end];
        if !content.windows(2).any(|pair| pair == b"\"\"") {
            return None;
        }
        let mut buf = Vec::with_capacity(content.len());
        let mut index = 0;
        while index < content.len() {
            buf.push(content[index]);
            index += if content[index] == b'"' { 2 } else { 1 };
        }
        Some(buf)
    }

    fn advance_quoted_field(&mut self, end: usize) -> Result<(), CsvError> {
        if end >= self.record.len() {
            self.pos = end;
            self.done = true;
            return Ok(());
        }
        if self.record[end] == self.delimiter {
            self.pos = end + 1;
            return Ok(());
        }
        Err(CsvError::TextAfterClosingQuote { offset: end })
    }

    fn next_bare(&mut self, start: usize) -> Result<Cow<'a, [u8]>, CsvError> {
        let mut offset = start;
        while offset < self.record.len() && self.record[offset] != self.delimiter {
            if self.record[offset] == b'"' {
                return Err(CsvError::QuoteInUnquotedField { offset });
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
        Ok(Cow::Borrowed(field))
    }
}

#[cfg(feature = "csv-frame-pipe")]
impl OwnFrame for CsvRecordCodec {
    type Source = Bytes;
    type Owned = Bytes;

    fn own_frame(source: &Bytes, frame: &&[u8]) -> Bytes {
        source.share(frame)
    }
}

#[cfg(feature = "csv-frame-pipe")]
impl Incomplete for CsvError {
    fn is_incomplete(&self) -> bool {
        matches!(self, CsvError::Incomplete)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::future::Future;
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};

    #[cfg(feature = "csv-frame-pipe")]
    use bytes::Bytes;
    #[cfg(feature = "csv-frame-pipe")]
    use proxima_primitives::pipe::Pipe;

    #[cfg(feature = "csv-frame-pipe")]
    use crate::codec_pipe::FrameCodecPipe;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/pg_catalog_head.csv");

    fn block_on<Fut: Future>(future: Fut) -> Fut::Output {
        let mut pinned = pin!(future);
        let mut context = Context::from_waker(Waker::noop());
        loop {
            if let Poll::Ready(output) = pinned.as_mut().poll(&mut context) {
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

    fn physical_lines() -> Vec<&'static [u8]> {
        FIXTURE
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| line.strip_suffix(b"\r").expect("physical line ends crlf"))
            .collect()
    }

    #[test]
    fn csv_fixture_frames_sixty_four_records_ending_at_record_sixty_three() {
        let records = fixture_records();
        assert_eq!(records.len(), 64, "fixture holds 64 records");
        let consumed: usize = records.iter().map(|record| record.len() + 2).sum();
        assert_eq!(consumed, FIXTURE.len(), "all fixture bytes are consumed");
        let first_field = fields(records[63], b',')
            .next()
            .expect("first field")
            .expect("fixture last record first field parses");
        assert_eq!(first_field.as_ref(), b"63", "last record starts at 63");
    }

    #[test]
    fn csv_record_two_title_keeps_its_embedded_crlf() {
        let records = fixture_records();
        let title = fields(records[2], b',')
            .nth(3)
            .expect("field 4")
            .expect("fixture record two title field parses");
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
        let first = iter.next().expect("field 1");
        let first = first.expect("first field of record 63 parses");
        assert!(matches!(first, Cow::Borrowed(_)), "field 1 borrows");
        assert_eq!(first.as_ref(), b"63", "record 63 first field is 63");
        let title = iter.nth(2).expect("field 4");
        let title = title.expect("title field of record 63 parses");
        assert!(matches!(title, Cow::Owned(_)), "title becomes owned");
        assert_eq!(title.as_ref(), b"The Number \"e\"", "title 63 unescapes");
    }

    #[test]
    fn csv_record_split_mid_quote_is_incomplete_until_the_rest_arrives() {
        let lines = physical_lines();
        let cut = lines[2].len() + 2;
        let mut record_two = lines[2].to_vec();
        record_two.extend_from_slice(b"\r\n");
        record_two.extend_from_slice(lines[3]);
        let codec = CsvRecordCodec::default();
        assert_eq!(
            codec.parse_frame(&record_two[..cut]),
            Err(CsvError::Incomplete),
            "cut after quoted crlf lf is incomplete"
        );
        let mut buf = record_two.clone();
        buf.extend_from_slice(b"\r\n");
        buf.extend_from_slice(lines[4]);
        let (parsed, consumed) = codec.parse_frame(&buf).expect("record 2 parses");
        assert_eq!(parsed, record_two, "record two parses back");
        assert_eq!(consumed, record_two.len() + 2, "whole record consumed");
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
            last_record(&FIXTURE[start..start + record_one.len()], b','),
            Ok(Some(record_one))
        );
        assert_eq!(last_record(b"", b','), Ok(None));
    }

    #[test]
    fn csv_unclosed_quote_at_end_of_input_names_its_offset() {
        assert_eq!(
            last_record(b"1,\"unclosed", b','),
            Err(CsvError::UnclosedQuote { offset: 2 }),
            "offset names the opening quote"
        );
    }

    #[test]
    fn csv_quote_inside_unquoted_field_errors() {
        let record = b"1,ab\"cd,3";
        let mut iter = fields(record, b',');
        let first = iter
            .next()
            .expect("field 1")
            .expect("quoted record first field parses");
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
        assert_eq!(parsed, record_two, "encoded record parses back");
        assert_eq!(
            consumed,
            record_two.len() + 2,
            "encoded record consumes two terminator bytes"
        );
    }

    #[cfg(feature = "csv-frame-pipe")]
    #[test]
    fn csv_frame_codec_pipe_returns_owned_record_and_consumed() {
        let lines = physical_lines();
        let pipe = FrameCodecPipe::new(CsvRecordCodec::default());
        let outcome =
            block_on(Pipe::call(&pipe, Bytes::from_static(FIXTURE))).expect("pipe call succeeds");
        let (record, consumed) = outcome.expect("complete record");
        assert_eq!(record.as_ref(), lines[0], "pipe returns the header record");
        assert_eq!(consumed, lines[0].len() + 2, "pipe reports record bytes");
        let mut record_two = lines[2].to_vec();
        record_two.extend_from_slice(b"\r\n");
        record_two.extend_from_slice(lines[3]);
        let cut = lines[2].len() + 2;
        let split = Bytes::copy_from_slice(&record_two[..cut]);
        let partial = block_on(Pipe::call(&pipe, split)).expect("pipe call succeeds");
        assert!(partial.is_none(), "split record returns none");
    }

    #[test]
    fn csv_semicolon_delimiter_frames_and_splits_fields() {
        let codec = CsvRecordCodec::new(b';', FrameLimits::default());
        let wire = b"63;\"The Number \"\"e\"\"\";en\r\n";
        let (record, consumed) = codec.parse_frame(wire).expect("semicolon wire parses");
        assert_eq!(record, &wire[..wire.len() - 2], "semicolon row keeps bytes");
        assert_eq!(consumed, wire.len(), "semicolon record consumes whole wire");
        let parsed: Vec<Vec<u8>> = fields(record, b';')
            .map(|field| field.expect("semicolon field decodes").into_owned())
            .collect();
        assert_eq!(
            parsed,
            [b"63".to_vec(), b"The Number \"e\"".to_vec(), b"en".to_vec()],
            "semicolon fields split and unescape"
        );
        assert_eq!(
            last_record(b"a;\"b\"", b';'),
            Ok(Some(&b"a;\"b\""[..])),
            "semicolon tail record is accepted"
        );
    }

    #[test]
    fn csv_text_after_closing_quote_errors() {
        assert_eq!(
            fields(b"\"ab\"cd,x", b',').next(),
            Some(Err(CsvError::TextAfterClosingQuote { offset: 4 })),
            "text after closing quote names its offset"
        );
    }

    #[test]
    fn csv_record_over_max_frame_bytes_is_frame_too_large() {
        let lines = physical_lines();
        let mut record_two = lines[2].to_vec();
        record_two.extend_from_slice(b"\r\n");
        record_two.extend_from_slice(lines[3]);
        let limits = FrameLimits::new(record_two.len() - 1, false);
        let codec = CsvRecordCodec::new(b',', limits);
        assert_eq!(
            codec.parse_frame(&record_two),
            Err(CsvError::FrameTooLarge {
                len: record_two.len(),
            }),
            "unterminated record over max frame bytes is too large"
        );
    }

    #[test]
    fn csv_bare_lf_ends_a_record() {
        let lines = physical_lines();
        let mut wire = lines[0].to_vec();
        wire.push(b'\n');
        wire.extend_from_slice(lines[1]);
        wire.push(b'\n');
        let codec = CsvRecordCodec::default();
        let (first, consumed) = codec
            .parse_frame(&wire)
            .expect("bare lf record zero parses");
        assert_eq!(first, lines[0], "bare lf ends record zero");
        assert_eq!(consumed, lines[0].len() + 1, "bare lf first is shorter");
        let (second, consumed) = codec
            .parse_frame(&wire[consumed..])
            .expect("bare lf record one parses");
        assert_eq!(second, lines[1], "bare lf ends record one");
        assert_eq!(consumed, lines[1].len() + 1, "bare lf second is shorter");
    }

    #[test]
    fn csv_fields_end_after_text_after_closing_quote() {
        let mut iter = fields(b"\"ab\"cd,x", b',');
        assert_eq!(
            iter.next(),
            Some(Err(CsvError::TextAfterClosingQuote { offset: 4 })),
            "fields yields text-after-quote error first"
        );
        assert_eq!(
            iter.next(),
            None,
            "fields ends after the text-after-quote error"
        );
    }

    #[test]
    fn csv_fields_end_after_an_unclosed_quote() {
        let mut iter = fields(b"\"ab,x", b',');
        assert_eq!(
            iter.next(),
            Some(Err(CsvError::UnclosedQuote { offset: 0 })),
            "fields yields unclosed-quote error first"
        );
        assert_eq!(
            iter.next(),
            None,
            "fields ends after the unclosed-quote error"
        );
    }

    #[test]
    fn csv_fields_end_after_a_quote_in_an_unquoted_field() {
        let mut iter = fields(b"ab\"cd,x", b',');
        assert_eq!(
            iter.next(),
            Some(Err(CsvError::QuoteInUnquotedField { offset: 2 })),
            "fields yields quote-in-unquoted-field error first"
        );
        assert_eq!(
            iter.next(),
            None,
            "fields ends after the quote-in-unquoted-field error"
        );
    }
}
