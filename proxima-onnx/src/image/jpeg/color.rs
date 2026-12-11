//! `build_ycc_rgb_table`, `jdcolor.c:217`, and `ycc_rgb_convert`, `jdcolext.c:31`: the fixed-point
//! Cr and Cb contributions with `SCALEBITS` 16 and `ONE_HALF` `1 << 15`, range-limited.

const SCALEBITS: u32 = 16;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);
const CR_TO_RED: i32 = 91881;
const CB_TO_BLUE: i32 = 116_130;
const CR_TO_GREEN: i32 = 46802;
const CB_TO_GREEN: i32 = 22554;
const CENTER: i32 = 128;

fn clamp_sample(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// One pixel. `luma_value` is `y`, `blue_offset` is `cb - CENTERJSAMPLE` (the `x` of `Cb_b_tab` and
/// `Cb_g_tab`) and `red_offset` is `cr - CENTERJSAMPLE` (the `x` of `Cr_r_tab` and `Cr_g_tab`).
pub fn ycc_to_rgb(luma: u8, blue_diff: u8, red_diff: u8) -> [u8; 3] {
    let luma_value = i32::from(luma);
    let blue_offset = i32::from(blue_diff) - CENTER;
    let red_offset = i32::from(red_diff) - CENTER;
    let red = (CR_TO_RED * red_offset + ONE_HALF) >> SCALEBITS;
    let blue = (CB_TO_BLUE * blue_offset + ONE_HALF) >> SCALEBITS;
    let green = (-CB_TO_GREEN * blue_offset + ONE_HALF - CR_TO_GREEN * red_offset) >> SCALEBITS;
    [
        clamp_sample(luma_value + red),
        clamp_sample(luma_value + green),
        clamp_sample(luma_value + blue),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_chroma_leaves_luma_unchanged() {
        assert_eq!(ycc_to_rgb(100, 128, 128), [100, 100, 100]);
    }

    #[test]
    fn ycbcr_pixel_goes_through_the_fixed_point_tables() {
        // cr 72: (91881 * 72 + 32768) >> 16 = 101; cb -28: (116130 * -28 + 32768) >> 16 = -50
        // green: (22554 * 28 + 32768 - 46802 * 72) >> 16 = -42
        assert_eq!(ycc_to_rgb(100, 100, 200), [201, 58, 50]);
    }

    #[test]
    fn ycbcr_pixel_altered_expectation_does_not_match() {
        assert_ne!(ycc_to_rgb(100, 100, 200), [201, 59, 50]);
    }

    #[test]
    fn out_of_range_sums_saturate() {
        // cr 127: red 250 + 178 clamps to 255; green (32768 - 46802 * 127) >> 16 = -91, 250 - 91 = 159
        assert_eq!(ycc_to_rgb(250, 128, 255), [255, 159, 250]);
    }
}
