//! The JP2 box walk and the codestream main header: `jp2.c` and `j2k.c` of OpenJPEG.

use alloc::vec::Vec;

use super::{ImageError, malformed, truncated, unsupported};

pub(super) struct Cursor<'bytes> {
    pub(super) data: &'bytes [u8],
    pub(super) pos: usize,
}

impl<'bytes> Cursor<'bytes> {
    pub(super) fn new(data: &'bytes [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(super) fn take(&mut self, count: usize) -> Result<&'bytes [u8], ImageError> {
        let end = self.pos.checked_add(count).ok_or(truncated("a field"))?;
        let bytes = self.data.get(self.pos..end).ok_or(truncated("a field"))?;
        self.pos = end;
        Ok(bytes)
    }

    pub(super) fn rest(&mut self) -> &'bytes [u8] {
        let bytes = self.data.get(self.pos..).unwrap_or_default();
        self.pos = self.data.len();
        bytes
    }

    pub(super) fn byte(&mut self) -> Result<u8, ImageError> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn be16(&mut self) -> Result<u16, ImageError> {
        let bytes = self.take(2)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    pub(super) fn be32(&mut self) -> Result<u32, ImageError> {
        let bytes = self.take(4)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(super) fn segment(&mut self) -> Result<&'bytes [u8], ImageError> {
        let length = usize::from(self.be16()?);
        self.take(length.checked_sub(2).ok_or(malformed("segment length"))?)
    }
}

pub(super) struct JpHeader {
    height: u32,
    width: u32,
    components: u16,
}

pub(super) type RawBox<'bytes> = ([u8; 4], &'bytes [u8]);

/// `opj_jp2_read_header_procedure`: LBox 0 runs to the end, LBox 1 reads the 8-byte XLBox.
pub(super) fn boxes(data: &[u8]) -> Result<Vec<RawBox<'_>>, ImageError> {
    let mut cursor = Cursor::new(data);
    let mut found = Vec::new();
    while cursor.pos < data.len() {
        let length = cursor.be32()?;
        let kind = <[u8; 4]>::try_from(cursor.take(4)?).map_err(|_| malformed("box type"))?;
        let body = match length {
            0 => cursor.rest(),
            1 => {
                let wide = u64::from(cursor.be32()?) << 32 | u64::from(cursor.be32()?);
                let size =
                    usize::try_from(wide.saturating_sub(16)).map_err(|_| truncated("a box"))?;
                cursor.take(size)?
            }
            other => cursor.take((other as usize).saturating_sub(8))?,
        };
        found.push((kind, body));
    }
    Ok(found)
}

/// `opj_jp2_read_ihdr`: height, width, component count, bits per component, compression type.
fn image_header(body: &[u8]) -> Result<JpHeader, ImageError> {
    let mut cursor = Cursor::new(body);
    let height = cursor.be32()?;
    let width = cursor.be32()?;
    let components = cursor.be16()?;
    let depth = cursor.byte()?;
    let compression = cursor.byte()?;
    if depth != 7 {
        return Err(unsupported("ihdr bits per component", u64::from(depth)));
    }
    if compression != 7 {
        return Err(unsupported("ihdr compression type", u64::from(compression)));
    }
    Ok(JpHeader {
        height,
        width,
        components,
    })
}

/// `opj_jp2_read_colr`: method 1 with enumerated colourspace 16 (sRGB) or 17 (grey).
fn colour_specification(body: &[u8]) -> Result<(), ImageError> {
    let mut cursor = Cursor::new(body);
    let method = cursor.byte()?;
    cursor.take(2)?;
    if method != 1 {
        return Err(unsupported("colr method", u64::from(method)));
    }
    match cursor.be32()? {
        16 | 17 => Ok(()),
        other => Err(unsupported("colr enumerated colourspace", u64::from(other))),
    }
}

/// `opj_jp2_read_jp2h`: the `ihdr` and `colr` boxes; `pclr` and `cdef` are refused.
pub(super) fn header_boxes(body: &[u8]) -> Result<JpHeader, ImageError> {
    let mut header = None;
    for (kind, data) in boxes(body)? {
        match &kind {
            b"ihdr" => header = Some(image_header(data)?),
            b"colr" => colour_specification(data)?,
            b"pclr" => return Err(unsupported("pclr palette box", 0)),
            b"cdef" => return Err(unsupported("cdef channel definition box", 0)),
            _ => {}
        }
    }
    header.ok_or(malformed("jp2h without an ihdr box"))
}

/// The tile, coding and quantization parameters the decode needs, in OpenJPEG's terms
/// `levels` is `numresolutions - 1`, `guard_bits` is `numgbits`, `exponents` are the `stepsizes`.
pub(super) struct Frame {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) components: usize,
    pub(super) levels: usize,
    pub(super) block_width: usize,
    pub(super) block_height: usize,
    pub(super) guard_bits: u32,
    pub(super) exponents: Vec<u32>,
}

#[derive(Default)]
struct Params {
    size: Option<(usize, usize, usize)>,
    coding: Option<(usize, usize, usize)>,
    quantization: Option<(u32, Vec<u32>)>,
}

fn check_tiling(cursor: &mut Cursor<'_>, width: u32, height: u32) -> Result<(), ImageError> {
    let (x_offset, y_offset) = (cursor.be32()?, cursor.be32()?);
    let (tile_width, tile_height) = (cursor.be32()?, cursor.be32()?);
    let (tile_x_offset, tile_y_offset) = (cursor.be32()?, cursor.be32()?);
    if x_offset != 0 || y_offset != 0 {
        return Err(unsupported(
            "SIZ image offset",
            u64::from(x_offset.max(y_offset)),
        ));
    }
    if tile_x_offset != 0 || tile_y_offset != 0 {
        let offset = tile_x_offset.max(tile_y_offset);
        return Err(unsupported("SIZ tile offset", u64::from(offset)));
    }
    if tile_width == 0 || tile_height == 0 {
        return Err(malformed("SIZ tile size"));
    }
    let tiles = u64::from(width.div_ceil(tile_width)) * u64::from(height.div_ceil(tile_height));
    match tiles {
        1 => Ok(()),
        other => Err(unsupported("SIZ tile count", other)),
    }
}

/// `opj_j2k_read_siz`: `Xsiz`, `Ysiz`, the tile grid, and per component `Ssiz`, `XRsiz`, `YRsiz`.
fn read_siz(body: &[u8]) -> Result<(usize, usize, usize), ImageError> {
    let mut cursor = Cursor::new(body);
    let profile = cursor.be16()?;
    let (width, height) = (cursor.be32()?, cursor.be32()?);
    if profile != 0 {
        return Err(unsupported("SIZ Rsiz", u64::from(profile)));
    }
    check_tiling(&mut cursor, width, height)?;
    let components = cursor.be16()?;
    if components != 1 && components != 3 {
        return Err(unsupported("SIZ component count", u64::from(components)));
    }
    for _ in 0..components {
        let (precision, across, down) = (cursor.byte()?, cursor.byte()?, cursor.byte()?);
        if precision != 7 {
            let field = "SIZ component precision and sign";
            return Err(unsupported(field, u64::from(precision)));
        }
        if across != 1 || down != 1 {
            let field = "SIZ component subsampling";
            return Err(unsupported(field, u64::from(across.max(down))));
        }
    }
    Ok((width as usize, height as usize, usize::from(components)))
}

fn refuse_unless(field: &'static str, value: u64, accepted: u64) -> Result<(), ImageError> {
    if value == accepted {
        Ok(())
    } else {
        Err(unsupported(field, value))
    }
}

/// `opj_j2k_read_cod`: `Scod`, progression order, layers, MCT, levels, code-block size and style.
fn read_cod(body: &[u8]) -> Result<(usize, usize, usize), ImageError> {
    let mut cursor = Cursor::new(body);
    let style = cursor.byte()?;
    let progression = cursor.byte()?;
    let layers = cursor.be16()?;
    let component_transform = cursor.byte()?;
    let levels = cursor.byte()?;
    let (block_width, block_height) = (cursor.byte()?, cursor.byte()?);
    let block_style = cursor.byte()?;
    let wavelet = cursor.byte()?;
    let flags = [
        (1, "COD precinct sizes"),
        (2, "COD SOP markers"),
        (4, "COD EPH markers"),
    ];
    for (mask, field) in flags {
        if style & mask != 0 {
            return Err(unsupported(field, u64::from(style)));
        }
    }
    refuse_unless("COD progression order", u64::from(progression), 0)?;
    refuse_unless("COD layer count", u64::from(layers), 1)?;
    refuse_unless(
        "COD multiple component transform",
        u64::from(component_transform),
        0,
    )?;
    refuse_unless("COD code-block style", u64::from(block_style), 0)?;
    refuse_unless("COD wavelet transform", u64::from(wavelet), 1)?;
    if levels > 32 || block_width + block_height > 8 {
        return Err(malformed("COD decomposition levels or code-block size"));
    }
    Ok((
        usize::from(levels),
        1 << (block_width + 2),
        1 << (block_height + 2),
    ))
}

/// `opj_j2k_read_qcd`: `Sqcd` holds the style (low 5 bits) and `numgbits`; each exponent byte
/// holds `expn` in its top 5 bits.
fn read_qcd(body: &[u8]) -> Result<(u32, Vec<u32>), ImageError> {
    let (first, exponents) = body.split_first().ok_or(truncated("QCD"))?;
    if first & 0x1f != 0 {
        return Err(unsupported(
            "QCD quantization style",
            u64::from(first & 0x1f),
        ));
    }
    Ok((
        u32::from(first >> 5),
        exponents.iter().map(|byte| u32::from(byte >> 3)).collect(),
    ))
}

fn frame_of(params: Params, header: &JpHeader) -> Result<Frame, ImageError> {
    let (width, height, components) = params.size.ok_or(malformed("missing SIZ marker"))?;
    let (levels, block_width, block_height) =
        params.coding.ok_or(malformed("missing COD marker"))?;
    let (guard_bits, exponents) = params.quantization.ok_or(malformed("missing QCD marker"))?;
    let agrees = header.width as usize == width
        && header.height as usize == height
        && usize::from(header.components) == components;
    if !agrees {
        return Err(malformed("ihdr size against SIZ"));
    }
    Ok(Frame {
        width,
        height,
        components,
        levels,
        block_width,
        block_height,
        guard_bits,
        exponents,
    })
}

/// `opj_j2k_read_sot` and `opj_j2k_read_sod`: one tile-part, whose `Psot` is counted from the
/// SOT marker; PLT and COM are skipped by length.
fn tile_part<'bytes>(
    cursor: &mut Cursor<'bytes>,
    marker_start: usize,
) -> Result<&'bytes [u8], ImageError> {
    let _length = cursor.be16()?;
    let tile = cursor.be16()?;
    let part_length = cursor.be32()?;
    let (part, parts) = (cursor.byte()?, cursor.byte()?);
    if tile != 0 {
        return Err(unsupported("SOT tile index", u64::from(tile)));
    }
    if part != 0 || parts != 1 {
        return Err(unsupported(
            "SOT tile-part count",
            u64::from(parts.max(part)),
        ));
    }
    loop {
        match cursor.be16()? {
            0xff93 => break,
            0xff58 | 0xff64 => {
                cursor.segment()?;
            }
            other => return Err(unsupported("tile-part header marker", u64::from(other))),
        }
    }
    let end = match part_length {
        0 => cursor.data.len().saturating_sub(2),
        length => marker_start + length as usize,
    };
    let body = cursor
        .data
        .get(cursor.pos..end)
        .ok_or(truncated("a tile-part"))?;
    cursor.pos = end;
    Ok(body)
}

/// The main header up to the first SOT, then that tile-part's packet data.
pub(super) fn codestream<'bytes>(
    data: &'bytes [u8],
    header: &JpHeader,
) -> Result<(Frame, &'bytes [u8]), ImageError> {
    let mut cursor = Cursor::new(data);
    if cursor.be16()? != 0xff4f {
        return Err(malformed("SOC marker"));
    }
    let mut params = Params::default();
    loop {
        let marker_start = cursor.pos;
        match cursor.be16()? {
            0xff51 => params.size = Some(read_siz(cursor.segment()?)?),
            0xff52 => params.coding = Some(read_cod(cursor.segment()?)?),
            0xff5c => params.quantization = Some(read_qcd(cursor.segment()?)?),
            0xff64 | 0xff55 | 0xff58 => {
                cursor.segment()?;
            }
            0xff90 => {
                let body = tile_part(&mut cursor, marker_start)?;
                let rest = cursor.rest();
                if !rest.is_empty() && rest != [0xff, 0xd9] {
                    return Err(unsupported("tile-part count", 2));
                }
                return Ok((frame_of(params, header)?, body));
            }
            other @ (0xff53 | 0xff5d | 0xff5e | 0xff5f | 0xff60 | 0xff61) => {
                return Err(unsupported("marker", u64::from(other)));
            }
            other => return Err(unsupported("main header marker", u64::from(other))),
        }
    }
}
