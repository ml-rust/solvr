//! Generic connected component labeling and measurement implementations.

use crate::common::grid::{earlier_neighbors, neighbor, unravel};
use crate::common::{host_f64, tensor_of};
use crate::morphology::traits::binary::StructuringElement;
use crate::morphology::traits::measurements::RegionProperties;
use numr::error::{Error, Result};
use numr::ops::ScatterReduceOp;
use numr::ops::{CompareOps, ConditionalOps, IndexingOps, ScalarOps, ShapeOps, TypeConversionOps};
use numr::prelude::DType;
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Connected component labeling, numbered from 1 in scan order.
///
/// Each element joins the regions of its neighbours that come before it in one
/// pass over a host copy: a union-find has no tensor-op form.
pub fn label_impl<R, C>(
    _client: &C,
    input: &Tensor<R>,
    structure: StructuringElement,
) -> Result<(Tensor<R>, usize)>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let shape = input.shape();
    if shape.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "input",
            reason: "label requires at least 1D input".to_string(),
        });
    }
    let data = host_f64(input)?;
    let neighbors = earlier_neighbors(shape.len(), matches!(structure, StructuringElement::Full));

    let mut parent: Vec<usize> = (0..data.len()).collect();
    let mut position = vec![0usize; shape.len()];
    for flat in 0..data.len() {
        unravel(flat, shape, &mut position);
        if data[flat] == 0.0 {
            continue;
        }
        for offsets in &neighbors {
            let other = neighbor(&position, offsets, 1, shape);
            if let Some(other) = other.filter(|&o| data[o] != 0.0) {
                let (a, b) = (root(&mut parent, flat), root(&mut parent, other));
                // The root is the first element of the region in scan order.
                parent[a.max(b)] = a.min(b);
            }
        }
    }

    let mut labels = vec![0.0f64; data.len()];
    let mut count = 0;
    for flat in 0..data.len() {
        if data[flat] == 0.0 {
            continue;
        }
        let first = root(&mut parent, flat);
        if first == flat {
            count += 1;
            labels[flat] = count as f64;
        } else {
            labels[flat] = labels[first];
        }
    }
    let labels = tensor_of(&labels, shape, input.dtype(), input.device())?;
    Ok((labels, count))
}

/// The root of `i`, halving the path to it.
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Find bounding boxes of labeled regions.
///
/// Returns CPU structs — API boundary transfer is acceptable.
pub fn find_objects_impl<R, C>(
    _client: &C,
    labels: &Tensor<R>,
    num_labels: usize,
) -> Result<Vec<RegionProperties>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let ndim = labels.ndim();
    let shape = labels.shape().to_vec();
    let data = host_f64(labels)?;

    if num_labels > data.len() {
        return Err(Error::InvalidArgument {
            arg: "num_labels",
            reason: format!("{} elements cannot hold {num_labels} labels", data.len()),
        });
    }
    let mut props: Vec<RegionProperties> = (1..=num_labels)
        .map(|label| RegionProperties {
            label,
            area: 0,
            bbox: {
                let mut b = vec![usize::MAX; ndim];
                b.extend(vec![0usize; ndim]);
                b
            },
        })
        .collect();

    let total: usize = shape.iter().product();
    for (flat_idx, &label_val_raw) in data.iter().enumerate().take(total) {
        let label_val = label_val_raw as usize;
        if label_val == 0 || label_val > num_labels {
            continue;
        }

        let prop = &mut props[label_val - 1];
        prop.area += 1;

        let mut remaining = flat_idx;
        for d in (0..ndim).rev() {
            let coord = remaining % shape[d];
            remaining /= shape[d];
            prop.bbox[d] = prop.bbox[d].min(coord);
            prop.bbox[ndim + d] = prop.bbox[ndim + d].max(coord);
        }
    }

    Ok(props)
}

/// The input and the bin of every element, both flat. Bin 0 collects the
/// background and any label outside `1..=num_labels`.
fn bins<R, C>(
    client: &C,
    input: &Tensor<R>,
    labels: &Tensor<R>,
    num_labels: usize,
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: TypeConversionOps<R> + RuntimeClient<R>,
{
    if labels.shape() != input.shape() {
        return Err(Error::ShapeMismatch {
            expected: input.shape().to_vec(),
            got: labels.shape().to_vec(),
        });
    }
    if num_labels == 0 || num_labels > input.numel() {
        return Err(Error::InvalidArgument {
            arg: "num_labels",
            reason: format!("expected 1 to {} labels, got {num_labels}", input.numel()),
        });
    }
    let bins: Vec<i64> = host_f64(labels)?
        .into_iter()
        .map(|l| {
            let label = l as i64;
            if (1..=num_labels as i64).contains(&label) {
                label
            } else {
                0
            }
        })
        .collect();
    let bins = Tensor::from_slice(&bins, &[bins.len()], input.device())?;
    let flat = client
        .cast(input, DType::F64)?
        .contiguous()?
        .reshape(&[input.numel()])?;
    Ok((flat, bins))
}

/// The sum of `values` in each of the bins `1..=num_labels`.
fn sum_bins<R, C>(
    client: &C,
    values: &Tensor<R>,
    bins: &Tensor<R>,
    num_labels: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: IndexingOps<R> + RuntimeClient<R>,
{
    let dst = Tensor::zeros(&[num_labels + 1], DType::F64, values.device())?;
    let sums = client.scatter_reduce(&dst, 0, bins, values, ScatterReduceOp::Sum, true)?;
    sums.narrow(0, 1, num_labels)?.contiguous()
}

/// Sum of input values per labeled region using scatter_reduce.
pub fn sum_labels_impl<R, C>(
    client: &C,
    input: &Tensor<R>,
    labels: &Tensor<R>,
    num_labels: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: IndexingOps<R> + TypeConversionOps<R> + RuntimeClient<R>,
{
    let (values, bins) = bins(client, input, labels, num_labels)?;
    let sums = sum_bins(client, &values, &bins, num_labels)?;
    client.cast(&sums, input.dtype())
}

/// Mean of input values per labeled region using scatter_reduce. The mean of a
/// label that marks nothing is 0.
pub fn mean_labels_impl<R, C>(
    client: &C,
    input: &Tensor<R>,
    labels: &Tensor<R>,
    num_labels: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + IndexingOps<R> + TypeConversionOps<R> + RuntimeClient<R>,
{
    let (values, bins) = bins(client, input, labels, num_labels)?;
    let ones = Tensor::ones(&[values.numel()], DType::F64, input.device())?;
    let sums = sum_bins(client, &values, &bins, num_labels)?;
    let counts = sum_bins(client, &ones, &bins, num_labels)?;
    let at_least_1 = Tensor::ones(&[num_labels], DType::F64, input.device())?;
    let means = client.div(&sums, &client.maximum(&counts, &at_least_1)?)?;
    client.cast(&means, input.dtype())
}

/// Center of mass per labeled region, `[num_labels, ndim]`. A region of no mass
/// has its center at 0.
pub fn center_of_mass_impl<R, C>(
    client: &C,
    input: &Tensor<R>,
    labels: &Tensor<R>,
    num_labels: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R>
        + IndexingOps<R>
        + TypeConversionOps<R>
        + ConditionalOps<R>
        + CompareOps<R>
        + ShapeOps<R>
        + RuntimeClient<R>,
{
    let device = input.device();
    let shape = input.shape().to_vec();
    let (values, bins) = bins(client, input, labels, num_labels)?;
    let mass = sum_bins(client, &values, &bins, num_labels)?;
    let zeros = Tensor::zeros(&[num_labels], DType::F64, device)?;
    let empty = client.eq(&mass, &zeros)?;

    let mut centers = Vec::with_capacity(shape.len());
    for (d, &size) in shape.iter().enumerate() {
        let stride: usize = shape[d + 1..].iter().product();
        let coords: Vec<f64> = (0..values.numel())
            .map(|i| (i / stride % size) as f64)
            .collect();
        let coords = Tensor::from_slice(&coords, &[coords.len()], device)?;
        let moment = sum_bins(client, &client.mul(&values, &coords)?, &bins, num_labels)?;
        let center = client.div(&moment, &mass)?;
        centers.push(client.where_cond(&empty, &zeros, &center)?);
    }
    let columns: Vec<&Tensor<R>> = centers.iter().collect();
    client.cast(&client.stack(&columns, 1)?, input.dtype())
}
