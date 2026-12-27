//! Generic cluster evaluation metrics implementation.

use crate::cluster::traits::metrics::HCVScore;
use crate::cluster::validation::{validate_cluster_dtype, validate_data_2d, validate_labels};
use crate::common::host_vec;
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{
    CompareOps, ConditionalOps, DistanceMetric, DistanceOps, IndexingOps, ReduceOps, ScalarOps,
    ShapeOps, TensorOps, TypeConversionOps, UnaryOps, UtilityOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use std::collections::BTreeMap;

/// Compute per-sample silhouette coefficients.
pub fn silhouette_samples_impl<R, C>(
    client: &C,
    data: &Tensor<R>,
    labels: &Tensor<R>,
    metric: DistanceMetric,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DistanceOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + TensorOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + ShapeOps<R>
        + UnaryOps<R>
        + UtilityOps<R>
        + IndexingOps<R>
        + TypeConversionOps<R>
        + RuntimeClient<R>,
{
    validate_cluster_dtype(data.dtype(), "silhouette_samples")?;
    validate_data_2d(data.shape(), "silhouette_samples")?;
    validate_labels(labels.shape(), labels.dtype(), "silhouette_samples")?;

    let n = data.shape()[0];
    let dtype = data.dtype();
    let device = data.device();

    let (labels, k) = compact_labels(labels, n)?;
    if k < 2 {
        return Err(Error::InvalidArgument {
            arg: "labels",
            reason: "the silhouette needs at least 2 clusters".to_string(),
        });
    }

    // Pairwise distance matrix [n, n]
    let dists = client.cdist(data, data, metric)?;

    // member[i, c] = 1 when point i is in cluster c
    let labels_f = client.cast(&labels, dtype)?.reshape(&[n, 1])?;
    let clusters = client.arange(0.0, k as f64, 1.0, dtype)?.reshape(&[1, k])?;
    let member = client.eq(&labels_f, &clusters)?;
    let counts = client.sum(&member, &[0], true)?; // [1, k]
    let sums = client.matmul(&dists, &member)?; // [n, k] distance to every cluster

    // a_i: mean distance to the rest of its own cluster
    let own_sum = client.sum(&client.mul(&sums, &member)?, &[1], false)?;
    let own_count = client.sum(&client.mul(&member, &counts)?, &[1], false)?;
    let ones = Tensor::<R>::ones(&[n], dtype, device)?;
    let others = client.maximum(&client.sub_scalar(&own_count, 1.0)?, &ones)?;
    let a_i = client.div(&own_sum, &others)?;

    // b_i: mean distance to the nearest other cluster
    let inf = Tensor::<R>::full_scalar(&[n, k], dtype, f64::INFINITY, device)?;
    let means = client.where_cond(&member, &inf, &client.div(&sums, &counts)?)?;
    let b_i = client.min(&means, &[1], false)?;

    // s_i = (b_i - a_i) / max(a_i, b_i), and 0 for a cluster of one
    let den = client.maximum(&a_i, &b_i)?;
    let tiny = Tensor::<R>::full_scalar(&[n], dtype, 1e-30, device)?;
    let score = client.div(&client.sub(&b_i, &a_i)?, &client.maximum(&den, &tiny)?)?;
    client.mul(&score, &client.gt(&own_count, &ones)?)
}

/// `labels` numbered 0..k without gaps, in increasing order of the original
/// labels, and k.
fn compact_labels<R: Runtime<DType = DType>>(
    labels: &Tensor<R>,
    n: usize,
) -> Result<(Tensor<R>, usize)> {
    let (compact, k) = compact(labels, n)?;
    Ok((Tensor::from_slice(&compact, &[n], labels.device())?, k))
}

fn compact<R: Runtime<DType = DType>>(labels: &Tensor<R>, n: usize) -> Result<(Vec<i64>, usize)> {
    let labels: Vec<i64> = host_vec(labels)?;
    if labels.len() != n {
        return Err(Error::ShapeMismatch {
            expected: vec![n],
            got: vec![labels.len()],
        });
    }
    let mut numbers: BTreeMap<i64, i64> = labels.iter().map(|&l| (l, 0)).collect();
    for (number, slot) in numbers.values_mut().enumerate() {
        *slot = number as i64;
    }
    let compact = labels.iter().map(|l| numbers[l]).collect();
    Ok((compact, numbers.len()))
}

/// Mean silhouette coefficient (scalar).
pub fn silhouette_score_impl<R, C>(
    client: &C,
    data: &Tensor<R>,
    labels: &Tensor<R>,
    metric: DistanceMetric,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DistanceOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + TensorOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + ShapeOps<R>
        + UnaryOps<R>
        + UtilityOps<R>
        + IndexingOps<R>
        + TypeConversionOps<R>
        + RuntimeClient<R>,
{
    let samples = silhouette_samples_impl(client, data, labels, metric)?;
    client.mean(&samples, &[0], false)
}

/// Calinski-Harabasz index.
pub fn calinski_harabasz_score_impl<R, C>(
    client: &C,
    data: &Tensor<R>,
    labels: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DistanceOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + TensorOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + ShapeOps<R>
        + UnaryOps<R>
        + UtilityOps<R>
        + IndexingOps<R>
        + TypeConversionOps<R>
        + RuntimeClient<R>,
{
    validate_cluster_dtype(data.dtype(), "calinski_harabasz_score")?;
    validate_data_2d(data.shape(), "calinski_harabasz_score")?;
    validate_labels(labels.shape(), labels.dtype(), "calinski_harabasz_score")?;

    let n = data.shape()[0];
    let d = data.shape()[1];
    let dtype = data.dtype();
    let device = data.device();

    let (labels, k) = compact_labels(labels, n)?;
    let labels = &labels;

    if k <= 1 || n <= k {
        return Tensor::<R>::full_scalar(&[], dtype, 0.0, device);
    }

    // Global centroid [1, d]
    let global_centroid = client.mean(data, &[0], true)?;

    // Compute cluster centroids and sizes via scatter_reduce
    let labels_exp = labels.unsqueeze(1)?.broadcast_to(&[n, d])?;
    let dst = Tensor::<R>::zeros(&[k, d], dtype, device)?;
    let cluster_sums = client.scatter_reduce(
        &dst,
        0,
        &labels_exp,
        data,
        numr::ops::ScatterReduceOp::Sum,
        false,
    )?;
    let counts = client.bincount(labels, None, k)?;
    let counts_f = client.cast(&counts, dtype)?;
    let counts_safe = client.maximum(&counts_f, &Tensor::<R>::ones(&[k], dtype, device)?)?;
    let counts_exp = counts_safe.unsqueeze(1)?.broadcast_to(&[k, d])?;
    let centroids = client.div(&cluster_sums, &counts_exp)?; // [k, d]

    // BGD: sum_k(n_k * ||c_k - c_global||^2)
    let diff = client.sub(&centroids, &global_centroid)?; // [k, d]
    let sq_diff = client.mul(&diff, &diff)?;
    let sq_dist_per_cluster = client.sum(&sq_diff, &[1], false)?; // [k]
    let weighted = client.mul(&sq_dist_per_cluster, &counts_f)?;
    let bgd = client.sum(&weighted, &[0], false)?; // scalar

    // WGD: sum of squared distances from each point to its centroid
    // Gather centroids for each point: centroids[labels[i]]
    let point_centroids = client.index_select(&centroids, 0, labels)?; // [n, d]
    let point_diff = client.sub(data, &point_centroids)?;
    let point_sq = client.mul(&point_diff, &point_diff)?;
    let wgd = client.sum(&point_sq, &[0, 1], false)?; // scalar

    // CH = (BGD / (k-1)) / (WGD / (n-k))
    let bgd_norm = client.div_scalar(&bgd, (k - 1) as f64)?;
    let wgd_norm = client.div_scalar(&wgd, (n - k) as f64)?;
    client.div(&bgd_norm, &wgd_norm)
}

/// Davies-Bouldin index.
pub fn davies_bouldin_score_impl<R, C>(
    client: &C,
    data: &Tensor<R>,
    labels: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DistanceOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + TensorOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + ShapeOps<R>
        + UnaryOps<R>
        + UtilityOps<R>
        + IndexingOps<R>
        + TypeConversionOps<R>
        + RuntimeClient<R>,
{
    validate_cluster_dtype(data.dtype(), "davies_bouldin_score")?;
    validate_data_2d(data.shape(), "davies_bouldin_score")?;
    validate_labels(labels.shape(), labels.dtype(), "davies_bouldin_score")?;

    let n = data.shape()[0];
    let d = data.shape()[1];
    let dtype = data.dtype();
    let device = data.device();

    let (labels, k) = compact_labels(labels, n)?;
    let labels = &labels;

    if k <= 1 {
        return Tensor::<R>::full_scalar(&[], dtype, 0.0, device);
    }

    // Compute centroids [k, d]
    let labels_exp = labels.unsqueeze(1)?.broadcast_to(&[n, d])?;
    let dst = Tensor::<R>::zeros(&[k, d], dtype, device)?;
    let cluster_sums = client.scatter_reduce(
        &dst,
        0,
        &labels_exp,
        data,
        numr::ops::ScatterReduceOp::Sum,
        false,
    )?;
    let counts = client.bincount(labels, None, k)?;
    let counts_f = client.cast(&counts, dtype)?;
    let counts_safe = client.maximum(&counts_f, &Tensor::<R>::ones(&[k], dtype, device)?)?;
    let counts_exp = counts_safe.unsqueeze(1)?.broadcast_to(&[k, d])?;
    let centroids = client.div(&cluster_sums, &counts_exp)?;

    // Intra-cluster mean distances S_i
    let point_centroids = client.index_select(&centroids, 0, labels)?; // [n, d]
    let point_diff = client.sub(data, &point_centroids)?;
    let point_dist =
        client.sqrt(&client.sum(&client.mul(&point_diff, &point_diff)?, &[1], false)?)?; // [n]

    // Sum distances per cluster, divide by count → S_i
    let dst_s = Tensor::<R>::zeros(&[k], dtype, device)?;
    let labels_1d = labels.reshape(&[n])?;
    let s_sums = client.scatter_reduce(
        &dst_s,
        0,
        &labels_1d,
        &point_dist,
        numr::ops::ScatterReduceOp::Sum,
        false,
    )?;
    let s_i = client.div(&s_sums, &counts_safe)?; // [k]

    // Inter-centroid distances [k, k]
    let inter_dists = client.cdist(&centroids, &centroids, DistanceMetric::Euclidean)?;

    // R_ij = (S_i + S_j) / M_ij
    let s_row = s_i.unsqueeze(1)?.broadcast_to(&[k, k])?; // [k, k]
    let s_col = s_i.unsqueeze(0)?.broadcast_to(&[k, k])?; // [k, k]
    let s_sum = client.add(&s_row, &s_col)?;

    // Avoid division by zero on diagonal
    let inter_safe = client.add(
        &inter_dists,
        &Tensor::<R>::full_scalar(&[1], dtype, 1e-10, device)?,
    )?;
    let r_matrix = client.div(&s_sum, &inter_safe)?;

    // Set diagonal to 0 (i != j)
    let idx = client.arange(0.0, k as f64, 1.0, dtype)?;
    let idx_row = idx.unsqueeze(1)?;
    let idx_col = idx.unsqueeze(0)?;
    let diag = client.eq(&idx_row, &idx_col)?;
    let diag_u8 = client.cast(&diag, DType::U8)?;
    let r_matrix = client.masked_fill(&r_matrix, &diag_u8, 0.0)?;

    // DB = mean of max_j(R_ij) for each i
    let max_r = client.max(&r_matrix, &[1], false)?; // [k]
    client.mean(&max_r, &[0], false)
}

/// How often each pair of labels occurs together, and how often each on its own.
struct Contingency {
    n: usize,
    pairs: BTreeMap<(usize, usize), usize>,
    by_true: Vec<usize>,
    by_pred: Vec<usize>,
}

impl Contingency {
    fn new<R: Runtime<DType = DType>>(
        labels_true: &Tensor<R>,
        labels_pred: &Tensor<R>,
        op: &'static str,
    ) -> Result<Self> {
        validate_labels(labels_true.shape(), labels_true.dtype(), op)?;
        validate_labels(labels_pred.shape(), labels_pred.dtype(), op)?;
        let n = labels_true.shape()[0];
        if n == 0 {
            return Err(Error::InvalidArgument {
                arg: "labels",
                reason: format!("{op} requires at least 1 label"),
            });
        }
        let (truth, n_true) = compact(labels_true, n)?;
        let (pred, n_pred) = compact(labels_pred, n)?;
        let mut table = Self {
            n,
            pairs: BTreeMap::new(),
            by_true: vec![0; n_true],
            by_pred: vec![0; n_pred],
        };
        for (&t, &p) in truth.iter().zip(&pred) {
            let (t, p) = (t as usize, p as usize);
            *table.pairs.entry((t, p)).or_default() += 1;
            table.by_true[t] += 1;
            table.by_pred[p] += 1;
        }
        Ok(table)
    }

    /// The entropy of a labelling with these cluster sizes.
    fn entropy(&self, sizes: &[usize]) -> f64 {
        let n = self.n as f64;
        -sizes
            .iter()
            .map(|&c| c as f64 / n)
            .map(|p| p * p.ln())
            .sum::<f64>()
    }

    /// The mutual information of the two labellings.
    fn mutual_information(&self) -> f64 {
        let n = self.n as f64;
        let mi: f64 = self
            .pairs
            .iter()
            .map(|(&(t, p), &c)| {
                let c = c as f64;
                let expected = self.by_true[t] as f64 * self.by_pred[p] as f64 / n;
                c / n * (c / expected).ln()
            })
            .sum();
        mi.max(0.0)
    }
}

fn pairs_of(count: usize) -> f64 {
    count as f64 * (count as f64 - 1.0) / 2.0
}

fn scalar<R: Runtime<DType = DType>>(value: f64, like: &Tensor<R>) -> Result<Tensor<R>> {
    Tensor::full_scalar(&[], DType::F64, value, like.device())
}

/// Adjusted Rand Index.
pub fn adjusted_rand_score_impl<R, C>(
    _client: &C,
    labels_true: &Tensor<R>,
    labels_pred: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let table = Contingency::new(labels_true, labels_pred, "adjusted_rand_score")?;
    let together: f64 = table.pairs.values().map(|&c| pairs_of(c)).sum();
    let in_true: f64 = table.by_true.iter().map(|&c| pairs_of(c)).sum();
    let in_pred: f64 = table.by_pred.iter().map(|&c| pairs_of(c)).sum();
    // Labellings that agree on every pair score 1, also when neither splits
    // anything, where the ratio below is 0 / 0.
    let score = if together == in_true && together == in_pred {
        1.0
    } else {
        let expected = in_true * in_pred / pairs_of(table.n);
        (together - expected) / ((in_true + in_pred) / 2.0 - expected)
    };
    scalar(score, labels_true)
}

/// Normalized Mutual Information.
pub fn normalized_mutual_info_score_impl<R, C>(
    _client: &C,
    labels_true: &Tensor<R>,
    labels_pred: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let table = Contingency::new(labels_true, labels_pred, "normalized_mutual_info_score")?;
    let entropies = table.entropy(&table.by_true) + table.entropy(&table.by_pred);
    // Two labellings that split nothing are the same.
    let score = if table.by_true.len() == 1 && table.by_pred.len() == 1 {
        1.0
    } else {
        2.0 * table.mutual_information() / entropies
    };
    scalar(score, labels_true)
}

/// Homogeneity, Completeness, V-Measure.
pub fn homogeneity_completeness_v_measure_impl<R, C>(
    _client: &C,
    labels_true: &Tensor<R>,
    labels_pred: &Tensor<R>,
) -> Result<HCVScore<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let table = Contingency::new(
        labels_true,
        labels_pred,
        "homogeneity_completeness_v_measure",
    )?;
    let mi = table.mutual_information();
    let share = |sizes: &[usize]| match sizes.len() {
        1 => 1.0,
        _ => mi / table.entropy(sizes),
    };
    let homogeneity = share(&table.by_true);
    let completeness = share(&table.by_pred);
    let sum = homogeneity + completeness;
    let v_measure = if sum == 0.0 {
        0.0
    } else {
        2.0 * homogeneity * completeness / sum
    };
    Ok(HCVScore {
        homogeneity: scalar(homogeneity, labels_true)?,
        completeness: scalar(completeness, labels_true)?,
        v_measure: scalar(v_measure, labels_true)?,
    })
}
