//! Tentative recurrent outputs. Row zero borrows the ordinary spare buffer.
//! No row replaces the live state until delivery has selected a prefix.
use alloc::vec::Vec;

pub(super) struct VerifiedRows<T> {
    extra: Vec<T>,
}

impl<T> VerifiedRows<T> {
    pub(super) const fn new() -> Self {
        Self { extra: Vec::new() }
    }

    /// Pair each root with storage in order. Retain capacity across steps.
    pub(super) fn outputs<'a, R, E>(
        &'a mut self,
        spare: &'a T,
        roots: &'a [R],
        mut allocate: impl FnMut(&T) -> Result<T, E>,
    ) -> Result<impl Iterator<Item = (&'a R, &'a T)>, E> {
        while self.extra.len() < roots.len().saturating_sub(1) {
            self.extra.push(allocate(spare)?);
        }
        Ok(roots.iter().zip(core::iter::once(spare).chain(&self.extra)))
    }

    pub(super) fn commit(
        &mut self,
        pair: &mut (T, T),
        second_is_live: bool,
        row: usize,
    ) -> Option<()> {
        let (live, spare) = if second_is_live {
            (&mut pair.1, &mut pair.0)
        } else {
            (&mut pair.0, &mut pair.1)
        };
        let selected = match row {
            0 => spare,
            n => self.extra.get_mut(n - 1)?,
        };
        core::mem::swap(live, selected);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_delivered_prefix_advances_the_live_state() {
        for second in [false, true] {
            for row in 0..3 {
                let mut pair = if second { (10, 1) } else { (1, 10) };
                let mut rows = VerifiedRows::new();
                let mut next = 10;
                let out = rows.outputs(&10, &[10, 20, 30], |_| {
                    next += 10;
                    Ok::<_, ()>(next)
                });
                assert!(out.is_ok_and(|mut outputs| outputs.all(|(a, b)| a == b)));
                assert_eq!(rows.commit(&mut pair, second, row), Some(()));
                assert_eq!(if second { pair.1 } else { pair.0 }, (row + 1) * 10);
                let before = pair;
                assert_eq!(rows.commit(&mut pair, second, 3), None);
                assert_eq!(pair, before);
                assert!(
                    rows.outputs(&10, &[0, 1], |_| Err(()))
                        .is_ok_and(|it| it.count() == 2)
                );
            }
        }
    }
}
