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
        if self.record[start] == b'"' {
            return Some(self.next_quoted(start));
        }
        Some(self.next_bare(start))
    }
}

impl<'a> Fields<'a> {
    fn next_quoted(&mut self, start: usize) -> Result<Cow<'a, [u8]>, CsvError> {
        let content_start = start + 1;
        let (content_end, end) = self.find_closing_quote(start, content_start)?;
        let mut owned = self.unescape_quotes(content_start, content_end);
        self.advance_quoted_field(content_start, content_end, end, &mut owned);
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

    fn advance_quoted_field(
        &mut self,
        content_start: usize,
        content_end: usize,
        end: usize,
        owned: &mut Option<Vec<u8>>,
    ) {
        if end < self.record.len() && self.record[end] == self.delimiter {
            self.pos = end + 1;
        } else if end >= self.record.len() {
            self.pos = end;
            self.done = true;
        } else {
            self.keep_trailing_text(content_start, content_end, end, owned);
        }
    }

    fn keep_trailing_text(
        &mut self,
        content_start: usize,
        content_end: usize,
        end: usize,
        owned: &mut Option<Vec<u8>>,
    ) {
        let mut offset = end;
        while offset < self.record.len() && self.record[offset] != self.delimiter {
            offset += 1;
        }
        if owned.is_none() {
            *owned = Some(self.record[content_start..content_end].to_vec());
        }
        if let Some(buf) = owned.as_mut() {
            buf.extend_from_slice(&self.record[end..offset]);
        }
        self.pos = offset + usize::from(offset < self.record.len());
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

    #[test]
    fn csv_fixture_frames_sixty_four_records_ending_at_record_sixty_three() {
        let records = fixture_records();
        assert_eq!(records.len(), 64, "fixture holds 64 records");
        let consumed: usize = records.iter().map(|record| record.len() + 2).sum();
        assert_eq!(consumed, FIXTURE.len(), "all fixture bytes are consumed");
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
            codec.parse_frame(&record_two[..=embedded]),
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
        let split = Bytes::copy_from_slice(&records[2][..=embedded]);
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
}
