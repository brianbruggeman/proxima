//! The MQ arithmetic decoder: `mqc.c` and `mqc_inl.h` of OpenJPEG.

/// `mqc_states` without the doubled mps copies: (`qeval`, next state on MPS, next state on LPS,
/// whether an LPS flips the MPS).
const STATES: [(u32, u8, u8, bool); 47] = [
    (0x5601, 1, 1, true),
    (0x3401, 2, 6, false),
    (0x1801, 3, 9, false),
    (0x0ac1, 4, 12, false),
    (0x0521, 5, 29, false),
    (0x0221, 38, 33, false),
    (0x5601, 7, 6, true),
    (0x5401, 8, 14, false),
    (0x4801, 9, 14, false),
    (0x3801, 10, 14, false),
    (0x3001, 11, 17, false),
    (0x2401, 12, 18, false),
    (0x1c01, 13, 20, false),
    (0x1601, 29, 21, false),
    (0x5601, 15, 14, true),
    (0x5401, 16, 14, false),
    (0x5101, 17, 15, false),
    (0x4801, 18, 16, false),
    (0x3801, 19, 17, false),
    (0x3401, 20, 18, false),
    (0x3001, 21, 19, false),
    (0x2801, 22, 19, false),
    (0x2401, 23, 20, false),
    (0x2201, 24, 21, false),
    (0x1c01, 25, 22, false),
    (0x1801, 26, 23, false),
    (0x1601, 27, 24, false),
    (0x1401, 28, 25, false),
    (0x1201, 29, 26, false),
    (0x1101, 30, 27, false),
    (0x0ac1, 31, 28, false),
    (0x09c1, 32, 29, false),
    (0x08a1, 33, 30, false),
    (0x0521, 34, 31, false),
    (0x0441, 35, 32, false),
    (0x02a1, 36, 33, false),
    (0x0221, 37, 34, false),
    (0x0141, 38, 35, false),
    (0x0111, 39, 36, false),
    (0x0085, 40, 37, false),
    (0x0049, 41, 38, false),
    (0x0025, 42, 39, false),
    (0x0015, 43, 40, false),
    (0x0009, 44, 41, false),
    (0x0005, 45, 42, false),
    (0x0001, 45, 43, false),
    (0x5601, 46, 46, false),
];

pub(super) const CONTEXT_RUN: usize = 17;
pub(super) const CONTEXT_UNIFORM: usize = 18;
pub(super) const CONTEXT_COUNT: usize = 19;

/// `opj_mqc_t`: `range` is `a`, `code` is `c`, `bits_left` is `ct`, `position` is `bp`.
pub(super) struct Decoder<'bytes> {
    data: &'bytes [u8],
    position: usize,
    range: u32,
    code: u32,
    bits_left: u32,
    state: [u8; CONTEXT_COUNT],
    mps: [u8; CONTEXT_COUNT],
}

impl<'bytes> Decoder<'bytes> {
    /// `opj_mqc_init_dec` with `opj_mqc_resetstates`: context 0 starts in state 4, the run
    /// context in state 3 and the uniform context in state 46.
    pub(super) fn new(data: &'bytes [u8]) -> Self {
        let mut state = [0; CONTEXT_COUNT];
        state[0] = 4;
        state[CONTEXT_RUN] = 3;
        state[CONTEXT_UNIFORM] = 46;
        let mut decoder = Self {
            data,
            position: 0,
            range: 0x8000,
            code: u32::from(data.first().copied().unwrap_or(0xff)) << 16,
            bits_left: 0,
            state,
            mps: [0; CONTEXT_COUNT],
        };
        decoder.byte_in();
        decoder.code <<= 7;
        decoder.bits_left -= 7;
        decoder
    }

    /// Bytes past the end read as `0xFF`, the artificial marker `opj_mqc_init_dec` appends.
    fn at(&self, index: usize) -> u32 {
        u32::from(self.data.get(index).copied().unwrap_or(0xff))
    }

    /// `opj_mqc_bytein_macro`.
    fn byte_in(&mut self) {
        let next = self.at(self.position + 1);
        if self.at(self.position) == 0xff && next > 0x8f {
            self.code += 0xff00;
            self.bits_left = 8;
        } else if self.at(self.position) == 0xff {
            self.position += 1;
            self.code += next << 9;
            self.bits_left = 7;
        } else {
            self.position += 1;
            self.code += next << 8;
            self.bits_left = 8;
        }
    }

    /// `opj_mqc_renormd_macro`.
    fn renormalize(&mut self) {
        loop {
            if self.bits_left == 0 {
                self.byte_in();
            }
            self.range <<= 1;
            self.code <<= 1;
            self.bits_left -= 1;
            if self.range >= 0x8000 {
                break;
            }
        }
    }

    /// `opj_mqc_decode_macro`: the decision for `context`, updating its state.
    pub(super) fn decode(&mut self, context: usize) -> u32 {
        let (interval, next_mps, next_lps, switch) = STATES[usize::from(self.state[context])];
        let mps = u32::from(self.mps[context]);
        self.range -= interval;
        let lps = if (self.code >> 16) < interval {
            let lps = self.range >= interval;
            self.range = interval;
            lps
        } else {
            self.code -= interval << 16;
            if self.range & 0x8000 != 0 {
                return mps;
            }
            self.range < interval
        };
        if lps {
            self.state[context] = next_lps;
            self.mps[context] ^= u8::from(switch);
        } else {
            self.state[context] = next_mps;
        }
        self.renormalize();
        if lps { 1 - mps } else { mps }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_two_decisions_follow_the_hand_traced_state_transitions() {
        let mut decoder = Decoder::new(&[0x84, 0xc7, 0x3b, 0xfc]);
        assert_eq!(
            (decoder.range, decoder.code, decoder.bits_left),
            (0x8000, 0x4263_8000, 1)
        );
        assert_eq!(decoder.decode(1), 0);
        assert_eq!(
            (decoder.state[1], decoder.range, decoder.code),
            (1, 0xac02, 0x84c7_0000)
        );
        assert_eq!(decoder.decode(1), 0);
        assert_eq!(
            (decoder.state[1], decoder.range, decoder.code),
            (2, 0xf002, 0xa18c_7600)
        );
    }

    #[test]
    fn altered_state_expectation_does_not_match() {
        let mut decoder = Decoder::new(&[0x84, 0xc7, 0x3b, 0xfc]);
        decoder.decode(1);
        decoder.decode(1);
        assert_ne!(decoder.state[1], 3);
    }

    #[test]
    fn first_sixteen_bits_of_the_standard_test_sequence() {
        let encoded = [
            0x84, 0xc7, 0x3b, 0xfc, 0xe1, 0xa1, 0x43, 0x04, 0x02, 0x20, 0x00, 0x00, 0x41, 0x0d,
            0xbb, 0x86, 0xf4, 0x31, 0x7f, 0xff, 0x88, 0xff, 0x37, 0x47, 0x1a, 0xdb, 0x6a, 0xdf,
            0xff, 0xac,
        ];
        let mut decoder = Decoder::new(&encoded);
        let decided: alloc::vec::Vec<u32> = (0..16).map(|_| decoder.decode(1)).collect();
        assert_eq!(decided, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]);
    }
}
