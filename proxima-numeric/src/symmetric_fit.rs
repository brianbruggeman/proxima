//! The signed, single-scale fits of one sub-block: ggml's `make_qx_quants` (Q6_K, ggml-quants.c:628)
//! and `make_q3_quants` with `do_rmse` (Q3_K, :697), selected by the [`SubFit`] of a layout's
//! [`SubSearch`].
//!
//! Both map the sub-block's signed peak to the most negative code, then refine the scale by the
//! `x * x`-weighted least squares `sum(w x l) / sum(w l l)`. Every multiply-add llama.cpp's compiler
//! contracts goes through [`FitOps::mul_add`], the encoder's one correctly rounded
//! multiply-add, shared with [`crate::range_fit`]. The element type is the caller's, carried by [`FitOps`].
//!
//! Teaching pointer: [`crate::two_level::encode_symmetric`] runs this per sub-block and quantizes
//! the sub-block scales; the min-max sibling is [`crate::range_fit::fit_range`].

use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::block_codec::MAX_SUB_ELEMENTS;
use crate::block_layout::{SubFit, SubSearch};
use crate::fit_scalar::FitOps;

impl<Real> FitOps<Real>
where
    Real: Copy
        + PartialOrd
        + From<i16>
        + Add<Output = Real>
        + Sub<Output = Real>
        + Mul<Output = Real>
        + Div<Output = Real>
        + Neg<Output = Real>,
{
    fn code_of(&self, scale: Real, value: Real, nmax: i32) -> i32 {
        (self.nearest)(scale * value).clamp(-nmax, nmax - 1)
    }

    fn peak_of(&self, input: &[Real]) -> (Real, Real) {
        let mut max = Real::from(0);
        let mut amax = Real::from(0);
        for &value in input {
            if (self.magnitude)(value) > amax {
                amax = (self.magnitude)(value);
                max = value;
            }
        }
        (max, amax)
    }

    /// Fits `input` to signed codes `-nmax..=nmax-1` under one scale: writes the raw
    /// (offset-binary) codes `code + nmax` and returns the scale. An all-zero sub-block writes raw
    /// zero and returns zero, as the C does.
    ///
    /// O(`nstep` * `input.len()`); no allocation.
    #[must_use]
    pub(crate) fn fit_symmetric(&self, search: &SubSearch, nmax: i32, input: &[Real], codes: &mut [u8]) -> Real {
        let (max, amax) = self.peak_of(input);
        if amax < self.group_max_eps {
            codes.fill(0);
            return Real::from(0);
        }
        match search.kind {
            SubFit::SymmetricScan => self.scan(search, nmax, max, input, codes),
            SubFit::SymmetricRefine | SubFit::MinMax => self.refine(search, nmax, max, input, codes),
        }
    }

    fn sums(&self, iscale: Real, nmax: i32, input: &[Real]) -> (Real, Real) {
        let (mut sumlx, mut suml2) = (Real::from(0), Real::from(0));
        for &value in input {
            let level = Real::from(self.code_of(iscale, value, nmax) as i16);
            let weight = value * value;
            sumlx = (self.mul_add)(weight * value, level, sumlx);
            suml2 = (self.mul_add)(weight * level, level, suml2);
        }
        (sumlx, suml2)
    }

    fn write_codes(&self, iscale: Real, nmax: i32, input: &[Real], codes: &mut [u8]) {
        for (slot, &value) in codes.iter_mut().zip(input) {
            *slot = (nmax + self.code_of(iscale, value, nmax)) as u8;
        }
    }

    fn scan(&self, search: &SubSearch, nmax: i32, max: Real, input: &[Real], codes: &mut [u8]) -> Real {
        let levels = Real::from(nmax as i16);
        let delta = Real::from(search.rdelta_tenths) / Real::from(10);
        let first = -levels / max;
        self.write_codes(first, nmax, input, codes);
        let (sumlx, suml2) = self.sums(first, nmax, input);
        let mut scale = if suml2 != Real::from(0) { sumlx / suml2 } else { Real::from(0) };
        let mut best = scale * sumlx;
        let reach = search.nstep as i16;
        for step in -reach..=reach {
            if step == 0 {
                continue;
            }
            let iscale = -(self.mul_add)(delta, Real::from(step), levels) / max;
            let (sumlx, suml2) = self.sums(iscale, nmax, input);
            if suml2 > Real::from(0) && sumlx * sumlx > best * suml2 {
                self.write_codes(iscale, nmax, input, codes);
                scale = sumlx / suml2;
                best = scale * sumlx;
            }
        }
        scale
    }

    fn refine(&self, search: &SubSearch, nmax: i32, max: Real, input: &[Real], codes: &mut [u8]) -> Real {
        let zero = Real::from(0);
        let iscale = -Real::from(nmax as i16) / max;
        let mut scratch = [0i32; MAX_SUB_ELEMENTS];
        let levels = &mut scratch[..input.len()];
        let (mut sumlx, mut suml2) = (zero, zero);
        for (level, &value) in levels.iter_mut().zip(input) {
            *level = self.code_of(iscale, value, nmax);
            let weight = value * value;
            let current = Real::from(*level as i16);
            sumlx = (self.mul_add)(weight * value, current, sumlx);
            suml2 = (self.mul_add)(weight * current, current, suml2);
        }
        for _ in 0..search.nstep {
            let mut changed = 0;
            for (level, &value) in levels.iter_mut().zip(input) {
                let weight = value * value;
                let current = Real::from(*level as i16);
                let mut slx = (self.mul_add)(-(weight * value), current, sumlx);
                if slx > zero {
                    let mut sl2 = (self.mul_add)(-(weight * current), current, suml2);
                    let new_level = (self.nearest)(value * sl2 / slx).clamp(-nmax, nmax - 1);
                    if new_level != *level {
                        let proposed = Real::from(new_level as i16);
                        slx = (self.mul_add)(weight * value, proposed, slx);
                        sl2 = (self.mul_add)(weight * proposed, proposed, sl2);
                        if sl2 > zero && slx * slx * suml2 > sumlx * sumlx * sl2 {
                            *level = new_level;
                            sumlx = slx;
                            suml2 = sl2;
                            changed += 1;
                        }
                    }
                }
            }
            if changed == 0 {
                break;
            }
        }
        for (slot, &level) in codes.iter_mut().zip(levels.iter()) {
            *slot = (level + nmax) as u8;
        }
        if suml2 > zero { sumlx / suml2 } else { zero }
    }
}
