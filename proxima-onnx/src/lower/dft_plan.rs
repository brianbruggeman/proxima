//! The DFT plan as pocketfft_c chooses it: the radix factor list of `cfftp::factorize`
//! (pocketfft_hdronly.h:1527) and the packed-or-Bluestein choice of the `pocketfft_c`
//! constructor (pocketfft_hdronly.h:2523). Everything is a function of the length.

use alloc::vec::Vec;

/// Which complex plan a length gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Engine {
    Packed,
    Bluestein,
}

// tenths decide exactly as the header's double compare whenever packed and padded costs are not
// equal; no length in 50..=65536 ties (see no_length_ties_between_packed_and_padded_costs)
const TENTHS: usize = 10;
const PENALTY_TENTHS: usize = 11;
const SMALL_PRIME_LIMIT: usize = 5;
const BLUESTEIN_MIN_LENGTH: usize = 50;

/// `cfftp::factorize`: 8s, then 4s, then one 2 swapped to the front, odd divisors, the remainder.
pub(super) fn factorize(length: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    let mut rest = length;
    while rest.is_multiple_of(8) {
        factors.push(8);
        rest >>= 3;
    }
    while rest.is_multiple_of(4) {
        factors.push(4);
        rest >>= 2;
    }
    if rest.is_multiple_of(2) {
        rest >>= 1;
        factors.push(2);
        let last = factors.len() - 1;
        factors.swap(0, last);
    }
    odd_factors(&mut factors, rest);
    factors
}

/// `rfftp::factorize` (pocketfft_hdronly.h:2349): 4s, then one 2 swapped to the front, odd divisors.
pub(super) fn real_factorize(length: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    let mut rest = length;
    while rest.is_multiple_of(4) {
        factors.push(4);
        rest >>= 2;
    }
    if rest.is_multiple_of(2) {
        rest >>= 1;
        factors.push(2);
        let last = factors.len() - 1;
        factors.swap(0, last);
    }
    odd_factors(&mut factors, rest);
    factors
}

fn odd_factors(factors: &mut Vec<usize>, mut rest: usize) {
    let mut divisor = 3;
    while divisor * divisor <= rest {
        while rest.is_multiple_of(divisor) {
            factors.push(divisor);
            rest /= divisor;
        }
        divisor += 2;
    }
    if rest > 1 {
        factors.push(rest);
    }
}

/// `util::largest_prime_factor`.
pub(super) fn largest_prime_factor(length: usize) -> usize {
    let mut rest = length;
    let mut largest = 1;
    while rest.is_multiple_of(2) {
        largest = 2;
        rest >>= 1;
    }
    let mut divisor = 3;
    while divisor * divisor <= rest {
        while rest.is_multiple_of(divisor) {
            largest = divisor;
            rest /= divisor;
        }
        divisor += 2;
    }
    if rest > 1 { rest } else { largest }
}

fn factor_cost_tenths(factor: usize) -> usize {
    if factor <= SMALL_PRIME_LIMIT {
        TENTHS * factor
    } else {
        PENALTY_TENTHS * factor
    }
}

/// `util::cost_guess` in tenths: each 2 costs 2, 3 and 5 cost themselves, larger factors 1.1x.
pub(super) fn cost_guess_tenths(length: usize) -> usize {
    let mut rest = length;
    let mut result = 0;
    while rest.is_multiple_of(2) {
        result += 2 * TENTHS;
        rest >>= 1;
    }
    let mut divisor = 3;
    while divisor * divisor <= rest {
        while rest.is_multiple_of(divisor) {
            result += factor_cost_tenths(divisor);
            rest /= divisor;
        }
        divisor += 2;
    }
    if rest > 1 {
        result += factor_cost_tenths(rest);
    }
    result * length
}

/// `util::good_size_cmplx`: the smallest composite of 2, 3, 5, 7 and 11 that is >= `length`.
pub(super) fn good_size(length: usize) -> usize {
    if length <= 12 {
        return length;
    }
    let mut best = 2 * length;
    let mut with_11 = 1;
    while with_11 < best {
        let mut with_7 = with_11;
        while with_7 < best {
            let mut with_5 = with_7;
            while with_5 < best {
                if let Some(exact) = scan_threes(with_5, length, &mut best) {
                    return exact;
                }
                with_5 = with_5.saturating_mul(5);
            }
            with_7 = with_7.saturating_mul(7);
        }
        with_11 = with_11.saturating_mul(11);
    }
    best
}

fn scan_threes(start: usize, length: usize, best: &mut usize) -> Option<usize> {
    let mut value = start;
    while value < length {
        value *= 2;
    }
    loop {
        if value < length {
            value *= 3;
        } else if value > length {
            *best = (*best).min(value);
            if value % 2 == 1 {
                return None;
            }
            value >>= 1;
        } else {
            return Some(length);
        }
    }
}

/// The `pocketfft_c` constructor's choice: lengths under 50 or whose largest prime factor
/// squared fits are packed; otherwise Bluestein when its guessed cost (x 1.5) undercuts.
pub(super) fn engine(length: usize) -> Engine {
    choose(length, 1)
}

/// The `pocketfft_r` constructor's choice: the same rule against half the packed cost.
pub(super) fn real_engine(length: usize) -> Engine {
    choose(length, 2)
}

fn choose(length: usize, packed_halvings: usize) -> Engine {
    let prime = if length < BLUESTEIN_MIN_LENGTH {
        0
    } else {
        largest_prime_factor(length)
    };
    if prime * prime <= length {
        return Engine::Packed;
    }
    let packed = cost_guess_tenths(length);
    let padded = 3 * cost_guess_tenths(good_size(2 * length - 1));
    if padded * packed_halvings < packed {
        Engine::Bluestein
    } else {
        Engine::Packed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factorize_follows_the_header_for_real_lengths() {
        let cases: [(usize, &[usize]); 11] = [
            (2, &[2]),
            (6, &[2, 3]),
            (8, &[8]),
            (10, &[2, 5]),
            (12, &[4, 3]),
            (16, &[2, 8]),
            (18, &[2, 3, 3]),
            (24, &[8, 3]),
            (64, &[8, 8]),
            (128, &[2, 8, 8]),
            (13, &[13]),
        ];
        for (length, expected) in cases {
            assert_eq!(factorize(length), expected, "length {length}");
        }
    }

    #[test]
    fn real_factorize_follows_the_header() {
        let cases: [(usize, &[usize]); 7] = [
            (2, &[2]),
            (8, &[2, 4]),
            (10, &[2, 5]),
            (12, &[4, 3]),
            (16, &[4, 4]),
            (100, &[4, 5, 5]),
            (101, &[101]),
        ];
        for (length, expected) in cases {
            assert_eq!(real_factorize(length), expected, "length {length}");
        }
        assert_ne!(real_factorize(8), [4, 2]);
    }

    #[test]
    fn the_real_plan_stays_packed_where_the_complex_plan_pads() {
        assert_eq!(engine(101), Engine::Bluestein);
        assert_eq!(real_engine(101), Engine::Packed);
    }

    #[test]
    fn factorize_altered_control_fails() {
        assert_ne!(factorize(10), [5, 2]);
    }

    #[test]
    fn largest_prime_factor_of_composites_and_primes() {
        assert_eq!(largest_prime_factor(1000), 5);
        assert_eq!(largest_prime_factor(2 * 101), 101);
        assert_eq!(largest_prime_factor(101), 101);
        assert_eq!(largest_prime_factor(64), 2);
    }

    #[test]
    fn good_size_is_the_next_smooth_number() {
        assert_eq!(good_size(12), 12);
        assert_eq!(good_size(13), 14);
        assert_eq!(good_size(17), 18);
        assert_eq!(good_size(99), 99);
        assert_eq!(good_size(201), 210);
        assert_eq!(good_size(105), 105);
    }

    #[test]
    fn cost_guess_matches_a_hand_sum() {
        assert_eq!(cost_guess_tenths(210), 177 * 210);
        assert_eq!(cost_guess_tenths(101), 11 * 101 * 101);
    }

    #[test]
    fn short_and_smooth_lengths_stay_packed() {
        for length in [1, 2, 10, 13, 47, 49, 64, 1000] {
            assert_eq!(engine(length), Engine::Packed, "length {length}");
        }
    }

    #[test]
    fn no_length_ties_between_packed_and_padded_costs() {
        let mut checked = 0;
        for length in 50..=65536 {
            let prime = largest_prime_factor(length);
            if prime * prime <= length {
                continue;
            }
            let padded = 3 * cost_guess_tenths(good_size(2 * length - 1));
            assert_ne!(padded, cost_guess_tenths(length), "length {length}");
            checked += 1;
        }
        assert!(checked > 10_000, "checked {checked}");
    }

    #[test]
    fn no_length_ties_between_packed_and_half_packed_costs() {
        let mut checked = 0;
        for length in 50..=65536 {
            let prime = largest_prime_factor(length);
            if prime * prime <= length {
                continue;
            }
            let padded = 3 * cost_guess_tenths(good_size(2 * length - 1));
            assert_ne!(2 * padded, cost_guess_tenths(length), "length {length}");
            checked += 1;
        }
        assert!(checked > 10_000, "checked {checked}");
    }

    #[test]
    fn the_real_plan_pads_prime_211_where_it_stays_packed_for_101() {
        assert_eq!(real_engine(211), Engine::Bluestein);
        assert_eq!(real_engine(101), Engine::Packed);
    }

    #[test]
    fn prime_101_goes_to_bluestein_where_53_and_97_do_not() {
        assert_eq!(3 * cost_guess_tenths(good_size(2 * 101 - 1)), 111_510);
        assert_eq!(cost_guess_tenths(101), 112_211);
        assert_eq!(engine(101), Engine::Bluestein);
        assert_eq!(engine(53), Engine::Packed);
        assert_eq!(engine(97), Engine::Packed);
    }
}
