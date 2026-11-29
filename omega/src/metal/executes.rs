pub use crate::msl::{executes, executes_for};

#[cfg(test)]
mod tests {
    use super::*;
    use proxima_tensor::Form;

    #[test]
    fn metal_grants_the_moe_top_k_form_it_fused_before_admission_was_a_value() {
        assert!(executes().forms.contains(Form::MoeTopK));
    }

    #[test]
    fn metal_grants_whole_attention_because_its_per_row_kernels_read_whole_planes() {
        assert!(executes().forms.contains(Form::WholeAttention));
    }

    #[test]
    fn metal_refuses_block_quantize_because_its_emitter_returns_not_supported() {
        assert!(!executes().forms.contains(Form::BlockQuantize));
    }
}
