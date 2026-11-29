//! Dumps the lowered plan of every shipped format: run length, code group, plane widths and lane
//! strides, the affine multiplier and bias, and which const run it selects.
#![allow(clippy::expect_used)]

use proxima_numeric::DecodePlan;
use proxima_numeric::decode_plan::LaneOps;
use proxima_numeric::NumericFormat;
use proxima_numeric::format::LevelTable;

fn main() {
    let ops = LaneOps {
        decode: proxima_numeric::float_layout_codec::decode,
        from_int: |value: i32| value as f32,
        mul_add: proxima_numeric::fused::mul_add,
        min_term: proxima_numeric::fused::min_term,
        scaled_sub: proxima_numeric::fused::scaled_sub,
    };
    for format in NumericFormat::ALL {
        let plan = DecodePlan::new(&format, |_| true).expect("plans");
        let name = format.name().unwrap_or("unnamed");
        let run = plan.run_len();
        let executor = plan.executor(&ops);
        let bytes = std::mem::size_of_val(&executor);
        let is_scalar = matches!(format, NumericFormat::Scalar(_));
        let strided = plan.strided_codes();
        let low = plan.low_plane().map(|a| (a.plane.bits, a.lane_stride, a.unit.map(|u| u.bytes)));
        let packed = match &format {
            NumericFormat::Block(layout) => layout.element.packed_radix,
            NumericFormat::Levels(levels) => levels.layout.element.packed_radix,
            NumericFormat::Scalar(_) => 0,
        };
        let kind = match &format {
            NumericFormat::Block(l) => format!("affine mul={} bias={} sub={}", l.multiplier, l.element.bias, l.sub.is_some()),
            NumericFormat::Levels(l) => match &l.levels {
                LevelTable::Explicit(_) => "explicit".to_owned(),
                LevelTable::Linear { .. } => "ladder".to_owned(),
                LevelTable::SignedGrid { lanes, .. } => format!("signedgrid lanes={lanes}"),
                LevelTable::SignedGrid64 { .. } => "signedgrid64".to_owned(),
                LevelTable::DeltaGrid { .. } => "deltagrid".to_owned(),
            },
            NumericFormat::Scalar(_) => "scalar".to_owned(),
        };
        println!("{name:12} scalar={is_scalar} run={run:?} strided={strided} low={low:?} radix={packed} exec_bytes={bytes} {kind}");
    }
}
