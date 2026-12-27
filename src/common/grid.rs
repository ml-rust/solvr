//! Walking the elements of an N-D array and their neighbours.

/// The offsets to the neighbours of an element that come first in row-major
/// order: those sharing a face, or with `corners` also an edge or a corner.
pub(crate) fn earlier_neighbors(ndim: usize, corners: bool) -> Vec<Vec<isize>> {
    if !corners {
        return (0..ndim)
            .map(|axis| {
                let mut offsets = vec![0; ndim];
                offsets[axis] = -1;
                offsets
            })
            .collect();
    }
    let mut all: Vec<Vec<isize>> = vec![vec![]];
    for _ in 0..ndim {
        all = all
            .into_iter()
            .flat_map(|o| [-1, 0, 1].map(|by| [o.as_slice(), &[by]].concat()))
            .collect();
    }
    all.retain(|o| o.iter().find(|&&by| by != 0) == Some(&-1));
    all
}

/// The coordinates of element `flat`, written to `position`.
pub(crate) fn unravel(mut flat: usize, shape: &[usize], position: &mut [usize]) {
    for (at, &size) in position.iter_mut().zip(shape).rev() {
        *at = flat % size;
        flat /= size;
    }
}

/// The element at `sign * offsets` from `position`, if the array has it.
pub(crate) fn neighbor(
    position: &[usize],
    offsets: &[isize],
    sign: isize,
    shape: &[usize],
) -> Option<usize> {
    position
        .iter()
        .zip(offsets)
        .zip(shape)
        .try_fold(0usize, |acc, ((&at, &by), &size)| {
            let at = at.checked_add_signed(sign * by).filter(|&at| at < size)?;
            Some(acc * size + at)
        })
}
