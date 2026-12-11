//! A counter-based normal generator: Philox4x32-10 feeding the Box-Muller sine branch.
//!
//! Element `i` of a draw is a pure function of `(seed, offset, i)`, so the generator is
//! stateless per element, parallel by construction and fixed-cost. It reproduces the noise a
//! CUDA-style `randn` yields, which is what lets a run be seeded by a number instead of by a
//! dumped file. [`RngKind`] is the typed value of the `rng` config key; [`Philox`] is the
//! generator it selects.
//!
//! Teaching pointer: [`Philox::fill_normal`] writes into a caller-owned slice and allocates
//! nothing; [`Philox::normal`] is the `alloc` convenience over it. The transcendental calls go
//! through `libm`, so the module builds at the no_std tier.

use core::fmt;
use core::str::FromStr;

use thiserror::Error;

const MULTIPLIER_LOW: u32 = 0xD251_1F53;
const MULTIPLIER_HIGH: u32 = 0xCD9E_8D57;
const KEY_BUMP_LOW: u32 = 0x9E37_79B9;
const KEY_BUMP_HIGH: u32 = 0xBB67_AE85;
const ROUNDS: u32 = 10;
const TWO_POW_NEG_32: f32 = 2.328_306_4e-10;
const TWO_POW_NEG_32_TAU: f32 = TWO_POW_NEG_32 * 6.283_185_5;
const STATE_WORDS: usize = 624;
const SHIFT: usize = 397;
const INIT_MULTIPLIER: u32 = 1_812_433_253;
const MATRIX_A: u32 = 0x9908_B0DF;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7FFF_FFFF;
const TEMPER_B: u32 = 0x9D2C_5680;
const TEMPER_C: u32 = 0xEFC6_0000;

/// The `rng` config key refused a value.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RngError {
    /// A generator the workspace names but does not implement.
    #[error("rng `{name}` is named but not implemented; use `philox`")]
    Unimplemented { name: &'static str },
    /// A string that names no generator.
    #[error("unknown rng `{given}`; the implemented generators are `philox` and `mt19937`")]
    Unknown { given: alloc_string::Owned },
    /// A generator was asked for through the constructor of a different kind.
    #[error("rng `{selected}` selects a different generator than the {wanted} one asked for")]
    WrongGenerator {
        selected: &'static str,
        wanted: &'static str,
    },
}

#[cfg(feature = "alloc")]
mod alloc_string {
    pub type Owned = alloc::string::String;
}
#[cfg(not(feature = "alloc"))]
mod alloc_string {
    pub type Owned = &'static str;
}

/// Which generator the `rng` config key selects.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RngKind {
    /// Philox4x32-10 with the Box-Muller sine branch; the default.
    #[default]
    Philox,
    /// MT19937 seeded the way numpy's legacy `RandomState(int)` seeds it.
    Mt19937,
}

impl RngKind {
    /// The config spelling of this generator.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Philox => "philox",
            Self::Mt19937 => "mt19937",
        }
    }

    /// Build the Philox generator for `seed`, offset 0; any other kind is refused by name.
    #[must_use = "the refusal names the kind that was selected"]
    pub const fn generator(self, seed: u64) -> Result<Philox, RngError> {
        match self {
            Self::Philox => Ok(Philox::new(seed)),
            Self::Mt19937 => Err(RngError::WrongGenerator {
                selected: self.name(),
                wanted: "philox",
            }),
        }
    }

    /// Build the MT19937 generator for `seed`; any other kind is refused by name. A separate
    /// constructor because the two generators share no draw shape: Philox is counter-based
    /// normals, MT19937 is a sequential 32-bit stream.
    #[must_use = "the refusal names the kind that was selected"]
    pub fn mt19937_generator(self, seed: u32) -> Result<Mt19937, RngError> {
        match self {
            Self::Mt19937 => Ok(Mt19937::new(seed)),
            Self::Philox => Err(RngError::WrongGenerator {
                selected: self.name(),
                wanted: "mt19937",
            }),
        }
    }
}

impl fmt::Display for RngKind {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.name())
    }
}

impl FromStr for RngKind {
    type Err = RngError;

    fn from_str(text: &str) -> Result<Self, RngError> {
        match text {
            "philox" | "philox4x32_10_box_muller" => Ok(Self::Philox),
            "mt19937" => Ok(Self::Mt19937),
            "std_default" => Err(RngError::Unimplemented {
                name: "std_default",
            }),
            "cpu" => Err(RngError::Unimplemented { name: "cpu" }),
            #[cfg(feature = "alloc")]
            other => Err(RngError::Unknown {
                given: other.into(),
            }),
            #[cfg(not(feature = "alloc"))]
            _ => Err(RngError::Unknown { given: "" }),
        }
    }
}

/// Philox4x32-10 with a Box-Muller normal transform: the seed and a per-draw offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Philox {
    seed: u64,
    offset: u32,
}

impl Philox {
    /// A generator at `seed`, offset 0.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { seed, offset: 0 }
    }

    /// Reseed and rewind the offset to 0.
    pub const fn manual_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.offset = 0;
    }

    /// The offset the next draw will use.
    #[must_use]
    pub const fn offset(&self) -> u32 {
        self.offset
    }

    /// Fill `out` with standard normals; element `i` uses counter `[offset, 0, i, 0]`.
    /// The offset then advances by one, whatever the length.
    pub fn fill_normal(&mut self, out: &mut [f32]) {
        let key = [self.seed as u32, (self.seed >> 32) as u32];
        for (index, slot) in out.iter_mut().enumerate() {
            let words = philox_block([self.offset, 0, index as u32, 0], key);
            *slot = box_muller(words[0] as f32, words[1] as f32);
        }
        self.offset = self.offset.wrapping_add(1);
    }

    /// `count` standard normals as a new vector.
    #[cfg(feature = "alloc")]
    #[must_use]
    pub fn normal(&mut self, count: usize) -> alloc::vec::Vec<f32> {
        let mut out = alloc::vec![0.0_f32; count];
        self.fill_normal(&mut out);
        out
    }
}

/// MT19937, initialised by `init_genrand` exactly as numpy's legacy `RandomState(int)` does, so
/// the stream matches `RandomState(seed)`. A sequential generator: each draw advances the state.
///
/// Teaching pointer: [`Mt19937::next_u32`] is the raw tempered word; [`Mt19937::next_u53`] is the
/// integer behind numpy's `random_sample` (`k / 2^53`), kept an integer so a comparison against a
/// threshold stays exact. The state is a fixed array, so the type builds with no allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mt19937 {
    words: [u32; STATE_WORDS],
    position: usize,
}

impl Mt19937 {
    /// A generator seeded like `RandomState(seed)`: `mt[0] = seed`,
    /// `mt[i] = 1812433253 * (mt[i-1] ^ (mt[i-1] >> 30)) + i`.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let mut words = [0_u32; STATE_WORDS];
        let mut previous = seed;
        for (index, word) in words.iter_mut().enumerate() {
            *word = previous;
            previous = INIT_MULTIPLIER
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32 + 1);
        }
        Self {
            words,
            position: STATE_WORDS,
        }
    }

    /// The next tempered 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        if self.position >= STATE_WORDS {
            self.twist();
        }
        let mut word = self.words[self.position];
        self.position += 1;
        word ^= word >> 11;
        word ^= (word << 7) & TEMPER_B;
        word ^= (word << 15) & TEMPER_C;
        word ^ (word >> 18)
    }

    /// The 53-bit integer `k` of numpy's `random_sample`, `(a >> 5) * 2^26 + (b >> 6)` over two
    /// outputs `a` then `b`; the sample is `k / 2^53`.
    pub fn next_u53(&mut self) -> u64 {
        let high = u64::from(self.next_u32() >> 5);
        let low = u64::from(self.next_u32() >> 6);
        (high << 26) | low
    }

    fn twist(&mut self) {
        for index in 0..STATE_WORDS {
            let joined = (self.words[index] & UPPER_MASK)
                | (self.words[(index + 1) % STATE_WORDS] & LOWER_MASK);
            let matrix = if joined & 1 == 1 { MATRIX_A } else { 0 };
            self.words[index] = self.words[(index + SHIFT) % STATE_WORDS] ^ (joined >> 1) ^ matrix;
        }
        self.position = 0;
    }
}

fn philox_round(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let product_low = u64::from(counter[0]) * u64::from(MULTIPLIER_LOW);
    let product_high = u64::from(counter[2]) * u64::from(MULTIPLIER_HIGH);
    [
        (product_high >> 32) as u32 ^ counter[1] ^ key[0],
        product_high as u32,
        (product_low >> 32) as u32 ^ counter[3] ^ key[1],
        product_low as u32,
    ]
}

fn philox_block(mut counter: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 1..ROUNDS {
        counter = philox_round(counter, key);
        key[0] = key[0].wrapping_add(KEY_BUMP_LOW);
        key[1] = key[1].wrapping_add(KEY_BUMP_HIGH);
    }
    philox_round(counter, key)
}

fn box_muller(first: f32, second: f32) -> f32 {
    let uniform = first * TWO_POW_NEG_32 + TWO_POW_NEG_32 / 2.0;
    let angle = second * TWO_POW_NEG_32_TAU + TWO_POW_NEG_32_TAU / 2.0;
    libm::sqrtf(-2.0 * libm::logf(uniform)) * libm::sinf(angle)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED_ZERO_SAMPLES: [u64; 3] = [
        4_943_272_583_565_992,
        6_441_853_127_788_339,
        5_429_209_831_737_675,
    ];

    #[test]
    fn philox_is_the_default_and_both_spellings_select_it() {
        assert_eq!(RngKind::default(), RngKind::Philox);
        assert_eq!("philox".parse::<RngKind>(), Ok(RngKind::Philox));
        assert_eq!(
            "philox4x32_10_box_muller".parse::<RngKind>(),
            Ok(RngKind::Philox)
        );
    }

    #[test]
    fn unimplemented_generators_are_refused_by_name() {
        for name in ["std_default", "cpu"] {
            let message = name.parse::<RngKind>().expect_err("refused").to_string();
            assert!(message.contains(name), "{message}");
        }
    }

    #[test]
    fn an_unknown_generator_is_refused_with_what_was_given() {
        let message = "mersenne"
            .parse::<RngKind>()
            .expect_err("refused")
            .to_string();
        assert!(message.contains("mersenne"), "{message}");
    }

    #[test]
    fn each_draw_advances_the_offset_and_changes_the_stream() {
        let mut generator = Philox::new(42);
        let first = generator.normal(8);
        let second = generator.normal(8);
        assert_eq!(generator.offset(), 2);
        assert_ne!(first, second);
        generator.manual_seed(42);
        assert_eq!(generator.normal(8), first);
    }

    #[test]
    fn mt19937_seed_zero_reproduces_numpys_first_random_samples() {
        let mut generator = Mt19937::new(0);
        let drawn: Vec<u64> = (0..3).map(|_| generator.next_u53()).collect();
        assert_eq!(drawn, SEED_ZERO_SAMPLES);
    }

    #[test]
    fn mt19937_a_wrong_expected_sample_is_caught() {
        let mut generator = Mt19937::new(0);
        assert_ne!(generator.next_u53(), SEED_ZERO_SAMPLES[0] + 1);
    }

    #[test]
    fn mt19937_seed_one_differs_and_the_stream_survives_a_twist() {
        let mut zero = Mt19937::new(0);
        let mut one = Mt19937::new(1);
        assert_ne!(zero.next_u32(), one.next_u32());
        let mut long = Mt19937::new(0);
        let wrapped: Vec<u32> = (0..1300).map(|_| long.next_u32()).collect();
        let mut again = Mt19937::new(0);
        assert!(wrapped.iter().all(|&word| word == again.next_u32()));
    }

    #[test]
    fn mt19937_is_selected_by_name_and_refused_by_the_philox_constructor() {
        let kind: RngKind = "mt19937".parse().expect("mt19937 is a named generator");
        assert_eq!(kind, RngKind::Mt19937);
        assert_eq!(
            kind.mt19937_generator(0).expect("selected"),
            Mt19937::new(0)
        );
        let refused = kind.generator(0).expect_err("philox constructor refuses");
        assert!(refused.to_string().contains("mt19937"), "{refused}");
        assert!(RngKind::Philox.mt19937_generator(0).is_err());
    }

    #[test]
    fn element_value_does_not_depend_on_draw_length() {
        let short = Philox::new(7).normal(4);
        let long = Philox::new(7).normal(64);
        assert_eq!(short[..], long[..4]);
    }
}
