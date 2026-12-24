//! Match the scale field to the high bytes stored in the affine fixture.
use proxima_numeric::{NumericFormat, float_layout::{FloatLayout, NAMED_LAYOUTS}};

pub fn prefix(bytes: usize) -> FloatLayout {
    let native = NumericFormat::host_element().element_layout().unwrap();
    NAMED_LAYOUTS.iter().map(|&(layout, _)| layout)
        .find(|layout| usize::from(layout.width()) == bytes * u8::BITS as usize
            && layout.is_mantissa_prefix_of(&native))
        .expect("fixture scale is a native mantissa prefix")
}
