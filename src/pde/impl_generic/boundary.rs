//! Reading boundary conditions.
use crate::DType;
use crate::common::host_f64;

use numr::runtime::Runtime;

use crate::pde::error::{PdeError, PdeResult};
use crate::pde::types::{BoundaryCondition, BoundarySide, BoundarySpec};

/// The condition on one side of a grid, with one value per node of that side.
///
/// The nodes of a side are in row-major order over the other axes.
#[derive(Debug, Clone, PartialEq)]
pub enum SideBc {
    /// Fixed values.
    Dirichlet(Vec<f64>),
    /// Fixed outward normal derivatives `du/dn`.
    Neumann(Vec<f64>),
    /// Wraps around to the opposite side.
    Periodic,
}

fn invalid(context: String) -> PdeError {
    PdeError::InvalidBoundary { context }
}

/// Conditions of every side as `[low, high]` per axis, and the sides in the
/// order in which they were given.
pub struct GridBoundary {
    pub sides: Vec<[SideBc; 2]>,
    /// `(axis, end)`, later ones win where Dirichlet sides meet.
    pub order: Vec<(usize, usize)>,
}

/// Read the conditions on a grid with `dims` nodes per axis.
///
/// Axis 0 runs from `Left` to `Right`, axis 1 from `Bottom` to `Top`, and
/// axis 2 from `Front` to `Back`. Sides that `boundary` does not name are held
/// at zero. A condition has one value for the whole side or one per node, and
/// a later one replaces an earlier one on the same side.
///
/// # Errors
///
/// An error for a side that the grid does not have, for a wrong number of
/// values, for a value that is not finite, and for a periodic side whose
/// opposite is not periodic.
pub fn read_boundary<R: Runtime<DType = DType>>(
    boundary: &[BoundarySpec<R>],
    dims: &[usize],
) -> PdeResult<GridBoundary> {
    let total: usize = dims.iter().product();
    let mut sides: Vec<[SideBc; 2]> = dims
        .iter()
        .map(|&d| [(); 2].map(|()| SideBc::Dirichlet(vec![0.0; total / d])))
        .collect();
    let mut order: Vec<(usize, usize)> = (0..dims.len()).flat_map(|a| [(a, 0), (a, 1)]).collect();

    for spec in boundary {
        let named = match spec.side {
            BoundarySide::Left => vec![(0, 0)],
            BoundarySide::Right => vec![(0, 1)],
            BoundarySide::Bottom => vec![(1, 0)],
            BoundarySide::Top => vec![(1, 1)],
            BoundarySide::Front => vec![(2, 0)],
            BoundarySide::Back => vec![(2, 1)],
            BoundarySide::All => (0..dims.len()).flat_map(|a| [(a, 0), (a, 1)]).collect(),
        };
        let values = match &spec.condition {
            BoundaryCondition::Dirichlet(v) | BoundaryCondition::Neumann(v) => host_f64(v)?,
            BoundaryCondition::Periodic => vec![],
        };
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!("a value on {:?} is not finite", spec.side)));
        }
        for (axis, end) in named {
            if axis >= dims.len() {
                return Err(invalid(format!(
                    "a {}-dimensional grid has no side {:?}",
                    dims.len(),
                    spec.side
                )));
            }
            let nodes = total / dims[axis];
            let spread = || match values.len() {
                1 => Ok(vec![values[0]; nodes]),
                n if n == nodes => Ok(values.clone()),
                n => Err(invalid(format!(
                    "{:?} has {n} values, expected 1 or {nodes}",
                    spec.side
                ))),
            };
            sides[axis][end] = match &spec.condition {
                BoundaryCondition::Dirichlet(_) => SideBc::Dirichlet(spread()?),
                BoundaryCondition::Neumann(_) => SideBc::Neumann(spread()?),
                BoundaryCondition::Periodic => SideBc::Periodic,
            };
            order.retain(|&side| side != (axis, end));
            order.push((axis, end));
        }
    }

    for (axis, [low, high]) in sides.iter().enumerate() {
        if (*low == SideBc::Periodic) != (*high == SideBc::Periodic) {
            return Err(invalid(format!(
                "Periodic BC must be applied to both sides of axis {axis} (paired)"
            )));
        }
    }
    Ok(GridBoundary { sides, order })
}

/// The values held at the left and right end of an interval, 0 by default.
///
/// # Errors
///
/// An error for anything but one Dirichlet value on `Left`, `Right` or `All`.
pub fn extract_dirichlet_1d_bcs<R: Runtime<DType = DType>>(
    boundary: &[BoundarySpec<R>],
    solver_name: &str,
) -> PdeResult<(f64, f64)> {
    let ends = read_boundary(boundary, &[2])?;
    match &ends.sides[0] {
        [SideBc::Dirichlet(left), SideBc::Dirichlet(right)] => Ok((left[0], right[0])),
        _ => Err(invalid(format!(
            "Only Dirichlet BCs supported for {solver_name}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};
    use numr::tensor::Tensor;

    fn values(v: &[f64]) -> Tensor<CpuRuntime> {
        Tensor::from_slice(v, &[v.len()], &CpuDevice::new()).unwrap()
    }

    fn spec(
        side: BoundarySide,
        condition: BoundaryCondition<CpuRuntime>,
    ) -> BoundarySpec<CpuRuntime> {
        BoundarySpec { side, condition }
    }

    #[test]
    fn unnamed_sides_are_held_at_zero() {
        let none: Vec<BoundarySpec<CpuRuntime>> = vec![];
        let b = read_boundary(&none, &[4, 3]).unwrap();
        assert_eq!(
            b.sides[0],
            [(); 2].map(|()| SideBc::Dirichlet(vec![0.0; 3]))
        );
        assert_eq!(
            b.sides[1],
            [(); 2].map(|()| SideBc::Dirichlet(vec![0.0; 4]))
        );
    }

    #[test]
    fn one_value_fills_a_side_and_later_conditions_replace_earlier_ones() {
        let b = read_boundary(
            &[
                spec(
                    BoundarySide::All,
                    BoundaryCondition::Dirichlet(values(&[7.0])),
                ),
                spec(
                    BoundarySide::Left,
                    BoundaryCondition::Neumann(values(&[1.0, 2.0, 3.0])),
                ),
            ],
            &[4, 3],
        )
        .unwrap();
        assert_eq!(b.sides[0][0], SideBc::Neumann(vec![1.0, 2.0, 3.0]));
        assert_eq!(b.sides[0][1], SideBc::Dirichlet(vec![7.0; 3]));
        assert_eq!(b.sides[1][1], SideBc::Dirichlet(vec![7.0; 4]));
        assert_eq!(b.order.last(), Some(&(0, 0)));
    }

    #[test]
    fn unusable_conditions_are_refused() {
        let dirichlet = |v: &[f64]| BoundaryCondition::Dirichlet(values(v));
        for (side, condition) in [
            (BoundarySide::Left, BoundaryCondition::Periodic),
            (BoundarySide::Left, dirichlet(&[1.0, 2.0])),
            (BoundarySide::Left, dirichlet(&[f64::NAN])),
            (BoundarySide::Back, dirichlet(&[1.0])),
        ] {
            assert!(read_boundary(&[spec(side, condition)], &[4, 3]).is_err());
        }
    }
}
