//! Generic hierarchical clustering implementation.
//!
//! The distances are computed on the device. Merging them is sequential, each
//! step reading what the last one wrote, so it runs on the host over one copy of
//! the condensed distances.

use crate::cluster::traits::hierarchy::{FClusterCriterion, LinkageMatrix, LinkageMethod};
use crate::cluster::validation::{validate_cluster_dtype, validate_data_2d};
use crate::common::{host_f64, tensor_of};
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{DistanceMetric, DistanceOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Compute linkage from condensed distance vector.
pub fn linkage_impl<R, C>(
    _client: &C,
    distances: &Tensor<R>,
    n: usize,
    method: LinkageMethod,
) -> Result<LinkageMatrix<R>>
where
    R: Runtime<DType = DType>,
    C: DistanceOps<R> + RuntimeClient<R>,
{
    validate_cluster_dtype(distances.dtype(), "linkage")?;
    if n < 2 {
        return Err(Error::InvalidArgument {
            arg: "n",
            reason: "linkage requires at least 2 points".to_string(),
        });
    }
    let pairs = n.checked_mul(n - 1).map(|p| p / 2);
    if distances.ndim() != 1 || pairs != Some(distances.numel()) {
        return Err(Error::InvalidArgument {
            arg: "distances",
            reason: format!(
                "{n} points need a 1-D tensor of n * (n - 1) / 2 distances, got shape {:?}",
                distances.shape()
            ),
        });
    }

    let dists = host_f64(distances)?;
    if dists.iter().any(|d| !d.is_finite()) {
        return Err(Error::InvalidArgument {
            arg: "distances",
            reason: "linkage requires finite distances".to_string(),
        });
    }
    let rows = merge_all(dists, n, method);
    let z = tensor_of(&rows, &[n - 1, 4], distances.dtype(), distances.device())?;
    Ok(LinkageMatrix { z })
}

/// Compute linkage from data points.
pub fn linkage_from_data_impl<R, C>(
    client: &C,
    data: &Tensor<R>,
    method: LinkageMethod,
    metric: DistanceMetric,
) -> Result<LinkageMatrix<R>>
where
    R: Runtime<DType = DType>,
    C: DistanceOps<R> + RuntimeClient<R>,
{
    validate_cluster_dtype(data.dtype(), "linkage")?;
    validate_data_2d(data.shape(), "linkage")?;
    let n = data.shape()[0];
    if n < 2 {
        return Err(Error::InvalidArgument {
            arg: "data",
            reason: "linkage requires at least 2 points".to_string(),
        });
    }
    linkage_impl(client, &client.pdist(data, metric)?, n, method)
}

/// The pairwise distances of the clusters still to merge.
struct Condensed {
    dists: Vec<f64>,
    n: usize,
}

impl Condensed {
    fn index(&self, a: usize, b: usize) -> usize {
        let (i, j) = if a < b { (a, b) } else { (b, a) };
        self.n * i - i * (i + 1) / 2 + j - i - 1
    }

    fn get(&self, a: usize, b: usize) -> f64 {
        self.dists[self.index(a, b)]
    }

    fn set(&mut self, a: usize, b: usize, d: f64) {
        let at = self.index(a, b);
        self.dists[at] = d;
    }

    /// The nearest active cluster after `i`, and its distance.
    fn nearest_after(&self, i: usize, size: &[usize]) -> (usize, f64) {
        let mut best = (usize::MAX, f64::INFINITY);
        for (j, &s) in size.iter().enumerate().skip(i + 1) {
            if s > 0 {
                let d = self.get(i, j);
                if best.0 == usize::MAX || d < best.1 {
                    best = (j, d);
                }
            }
        }
        best
    }
}

/// Merge the two nearest clusters until one is left. Returns the `[n - 1, 4]`
/// rows of the linkage matrix.
///
/// Each slot keeps its nearest later slot, so a step rescans only the slots
/// whose nearest neighbour was one of the two clusters merged.
fn merge_all(dists: Vec<f64>, n: usize, method: LinkageMethod) -> Vec<f64> {
    let mut dists = Condensed { dists, n };
    // Points in the cluster held by a slot, 0 once it has been merged away.
    let mut size = vec![1usize; n];
    let mut id: Vec<usize> = (0..n).collect();
    let mut nearest: Vec<(usize, f64)> = (0..n).map(|i| dists.nearest_after(i, &size)).collect();
    let mut rows = Vec::with_capacity((n - 1) * 4);

    for step in 0..n - 1 {
        let mut x = usize::MAX;
        for i in 0..n {
            if size[i] > 0
                && nearest[i].0 != usize::MAX
                && (x == usize::MAX || nearest[i].1 < nearest[x].1)
            {
                x = i;
            }
        }
        let (y, d) = nearest[x];
        let (nx, ny) = (size[x], size[y]);
        rows.extend([
            id[x].min(id[y]) as f64,
            id[x].max(id[y]) as f64,
            d,
            (nx + ny) as f64,
        ]);

        // The merged cluster takes slot y.
        size[x] = 0;
        size[y] = nx + ny;
        id[y] = n + step;
        for k in 0..n {
            if size[k] == 0 || k == y {
                continue;
            }
            let merged = distance_to_merged(
                method,
                (dists.get(k, x), dists.get(k, y), d),
                (nx as f64, ny as f64, size[k] as f64),
            );
            dists.set(k, y, merged);
            if k < y {
                if nearest[k].0 == x || (nearest[k].0 == y && merged > nearest[k].1) {
                    nearest[k] = dists.nearest_after(k, &size);
                } else if merged < nearest[k].1 || nearest[k].0 == y {
                    nearest[k] = (y, merged);
                }
            }
        }
        nearest[y] = dists.nearest_after(y, &size);
    }
    rows
}

/// The Lance-Williams distance from cluster k to the merger of i and j, given
/// the distances (ki, kj, ij) and the sizes (i, j, k).
fn distance_to_merged(
    method: LinkageMethod,
    (ki, kj, ij): (f64, f64, f64),
    (ni, nj, nk): (f64, f64, f64),
) -> f64 {
    let n = ni + nj;
    match method {
        LinkageMethod::Single => ki.min(kj),
        LinkageMethod::Complete => ki.max(kj),
        LinkageMethod::Average => (ni * ki + nj * kj) / n,
        LinkageMethod::Weighted => (ki + kj) / 2.0,
        LinkageMethod::Centroid => {
            let sq = (ni * ki * ki + nj * kj * kj - ni * nj * ij * ij / n) / n;
            sq.max(0.0).sqrt()
        }
        LinkageMethod::Median => {
            let sq = (ki * ki + kj * kj) / 2.0 - ij * ij / 4.0;
            sq.max(0.0).sqrt()
        }
        LinkageMethod::Ward => {
            let sq = ((ni + nk) * ki * ki + (nj + nk) * kj * kj - nk * ij * ij) / (n + nk);
            sq.max(0.0).sqrt()
        }
    }
}

/// One row of a linkage matrix.
struct Merge {
    left: usize,
    right: usize,
    distance: f64,
}

/// The merges of `z`, checked to describe one tree: every row joins two clusters
/// that exist by then and that no other row has joined.
fn read_merges<R: Runtime<DType = DType>>(z: &LinkageMatrix<R>) -> Result<Vec<Merge>> {
    let invalid = |reason: String| Error::InvalidArgument { arg: "z", reason };
    let &[m, 4] = z.z.shape() else {
        return Err(invalid(format!(
            "a linkage matrix is [n - 1, 4], got {:?}",
            z.z.shape()
        )));
    };
    if m == 0 {
        return Err(invalid("a linkage matrix needs at least 1 row".to_string()));
    }

    let n = m + 1;
    let mut used = vec![false; n + m];
    let mut merges = Vec::with_capacity(m);
    for (step, row) in host_f64(&z.z)?.as_chunks::<4>().0.iter().enumerate() {
        let mut ids = [0usize; 2];
        for (id, &v) in ids.iter_mut().zip(row) {
            if v.fract() != 0.0 || v < 0.0 || v >= (n + step) as f64 {
                return Err(invalid(format!(
                    "row {step} joins {v}, which does not exist"
                )));
            }
            *id = v as usize;
            if std::mem::replace(&mut used[*id], true) {
                return Err(invalid(format!(
                    "row {step} joins {v}, which is already joined"
                )));
            }
        }
        merges.push(Merge {
            left: ids[0],
            right: ids[1],
            distance: row[2],
        });
    }
    Ok(merges)
}

/// The labels left when only the merges in `keep` happen, numbered from 0 in the
/// order the clusters first appear.
fn flat_labels(merges: &[Merge], keep: impl Fn(usize) -> bool) -> Vec<i64> {
    let n = merges.len() + 1;
    let mut group = vec![usize::MAX; n + merges.len()];
    // Walking from the root down, a node passes its group on if its merge is
    // kept; otherwise each child starts a group of its own.
    for step in (0..merges.len()).rev() {
        let node = n + step;
        for child in [merges[step].left, merges[step].right] {
            group[child] = match (keep(step), group[node]) {
                (false, _) => child,
                (true, usize::MAX) => node,
                (true, g) => g,
            };
        }
    }

    let mut number = vec![-1i64; group.len()];
    let mut next = 0;
    group[..n]
        .iter()
        .map(|&g| {
            if number[g] < 0 {
                number[g] = next;
                next += 1;
            }
            number[g]
        })
        .collect()
}

fn cut(merges: &[Merge], criterion: FClusterCriterion) -> Result<Vec<i64>> {
    let n = merges.len() + 1;
    match criterion {
        FClusterCriterion::Distance(threshold) => {
            // A centroid or median merge can be nearer than one below it, so a
            // merge counts with the largest distance in its subtree.
            let mut height = vec![f64::NEG_INFINITY; n + merges.len()];
            for (step, m) in merges.iter().enumerate() {
                height[n + step] = m.distance.max(height[m.left]).max(height[m.right]);
            }
            Ok(flat_labels(merges, |step| height[n + step] <= threshold))
        }
        FClusterCriterion::MaxClust(0) => Err(Error::InvalidArgument {
            arg: "n_clusters",
            reason: "cannot cut a tree into 0 clusters".to_string(),
        }),
        FClusterCriterion::MaxClust(k) => {
            let kept = n.saturating_sub(k);
            Ok(flat_labels(merges, |step| step < kept))
        }
    }
}

/// Cut dendrogram to form flat clusters.
pub fn fcluster_impl<R, C>(
    _client: &C,
    z: &LinkageMatrix<R>,
    criterion: FClusterCriterion,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let labels = cut(&read_merges(z)?, criterion)?;
    Tensor::from_slice(&labels, &[labels.len()], z.z.device())
}

/// Cluster data directly (linkage + fcluster).
pub fn fclusterdata_impl<R, C>(
    client: &C,
    data: &Tensor<R>,
    criterion: FClusterCriterion,
    method: LinkageMethod,
    metric: DistanceMetric,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DistanceOps<R> + RuntimeClient<R>,
{
    let z = linkage_from_data_impl(client, data, method, metric)?;
    fcluster_impl(client, &z, criterion)
}

/// Get leaves in dendrogram order.
pub fn leaves_list_impl<R, C>(_client: &C, z: &LinkageMatrix<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let merges = read_merges(z)?;
    let n = merges.len() + 1;
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![2 * n - 2];
    while let Some(node) = stack.pop() {
        if node < n {
            order.push(node as i64);
        } else {
            stack.push(merges[node - n].right);
            stack.push(merges[node - n].left);
        }
    }
    Tensor::from_slice(&order, &[n], z.z.device())
}

/// Cut tree at multiple cluster counts.
/// Returns [n, len(n_clusters)] I64 tensor.
pub fn cut_tree_impl<R, C>(
    _client: &C,
    z: &LinkageMatrix<R>,
    n_clusters: &[usize],
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    if n_clusters.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "n_clusters",
            reason: "cut_tree needs at least 1 cluster count".to_string(),
        });
    }
    let merges = read_merges(z)?;
    let (n, m) = (merges.len() + 1, n_clusters.len());
    let mut table = vec![0i64; n * m];
    for (column, &k) in n_clusters.iter().enumerate() {
        for (point, label) in cut(&merges, FClusterCriterion::MaxClust(k))?
            .into_iter()
            .enumerate()
        {
            table[point * m + column] = label;
        }
    }
    Tensor::from_slice(&table, &[n, m], z.z.device())
}
