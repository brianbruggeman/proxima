//! `VP8ParseQuant` of libwebp `dec_quant_dec.c:50` (RFC 6386 paragraph 9.6 and 14.1): the dc and
//! ac step tables and the per-segment dequantisation matrices.
//!
//! Names map to libwebp as: `luma` is `y1_mat`, `luma_dc_transform` is `y2_mat`, `chroma` is
//! `uv_mat`; index 0 is the dc step and index 1 the ac step.

use super::bool_decoder::BoolDecoder;
use super::header::SegmentHeader;

const SEGMENTS: usize = 4;
const DC_TABLE: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];
const AC_TABLE: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QuantMatrix {
    pub luma: [i32; 2],
    pub luma_dc_transform: [i32; 2],
    pub chroma: [i32; 2],
}

fn step(table: &[i32; 128], index: i32, top: i32) -> i32 {
    table[index.clamp(0, top) as usize]
}

fn optional_delta(decoder: &mut BoolDecoder<'_>) -> i32 {
    if decoder.get_flag() {
        decoder.get_signed_value(4)
    } else {
        0
    }
}

struct Deltas {
    luma_dc: i32,
    transform_dc: i32,
    transform_ac: i32,
    chroma_dc: i32,
    chroma_ac: i32,
}

fn matrix_for(base: i32, deltas: &Deltas) -> QuantMatrix {
    let transform_ac = (step(&AC_TABLE, base + deltas.transform_ac, 127) * 101_581) >> 16;
    QuantMatrix {
        luma: [
            step(&DC_TABLE, base + deltas.luma_dc, 127),
            step(&AC_TABLE, base, 127),
        ],
        luma_dc_transform: [
            step(&DC_TABLE, base + deltas.transform_dc, 127) * 2,
            transform_ac.max(8),
        ],
        chroma: [
            step(&DC_TABLE, base + deltas.chroma_dc, 117),
            step(&AC_TABLE, base + deltas.chroma_ac, 127),
        ],
    }
}

/// Reads the quantiser indices and builds one matrix per segment.
pub fn parse_quant(
    decoder: &mut BoolDecoder<'_>,
    segment: &SegmentHeader,
) -> [QuantMatrix; SEGMENTS] {
    let base = decoder.get_value(7) as i32;
    let deltas = Deltas {
        luma_dc: optional_delta(decoder),
        transform_dc: optional_delta(decoder),
        transform_ac: optional_delta(decoder),
        chroma_dc: optional_delta(decoder),
        chroma_ac: optional_delta(decoder),
    };
    let mut matrices = [matrix_for(base, &deltas); SEGMENTS];
    if segment.use_segment {
        for (index, matrix) in matrices.iter_mut().enumerate() {
            let relative = if segment.absolute_delta { 0 } else { base };
            *matrix = matrix_for(segment.quantizer[index] + relative, &deltas);
        }
    }
    matrices
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_DELTAS: Deltas = Deltas {
        luma_dc: 0,
        transform_dc: 0,
        transform_ac: 0,
        chroma_dc: 0,
        chroma_ac: 0,
    };

    #[test]
    fn base_index_zero_reads_the_first_table_entries_and_floors_the_transform_ac_at_eight() {
        let matrix = matrix_for(0, &NO_DELTAS);
        assert_eq!(matrix.luma, [4, 4]);
        assert_eq!(matrix.luma_dc_transform, [8, 8]);
        assert_eq!(matrix.chroma, [4, 4]);
    }

    #[test]
    fn base_index_127_reads_the_last_entries_and_scales_transform_ac_by_155_percent() {
        let matrix = matrix_for(127, &NO_DELTAS);
        assert_eq!(matrix.luma, [157, 284]);
        assert_eq!(matrix.luma_dc_transform, [314, 284 * 155 / 100]);
        assert_eq!(matrix.chroma, [132, 284]);
    }

    #[test]
    fn altered_expectation_on_the_last_entry_differs() {
        assert_ne!(matrix_for(127, &NO_DELTAS).luma, [157, 283]);
    }
}
