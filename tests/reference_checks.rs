//! Results compared with a direct computation from the definition, over random
//! inputs.

use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};
use solvr::cluster::*;
use solvr::interpolate::*;
use solvr::morphology::*;
use solvr::signal::traits::extrema::{ExtremaAlgorithms, ExtremumMode};
use solvr::signal::traits::medfilt::MedianFilterAlgorithms;
use solvr::signal::*;
use solvr::spatial::*;

type T = Tensor<CpuRuntime>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.unit() * 2.0 - 1.0).collect()
    }
}

fn cpu() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn t(v: &[f64], shape: &[usize]) -> T {
    T::from_slice(v, shape, &CpuDevice::new()).unwrap()
}

fn ti(v: &[i64], shape: &[usize]) -> T {
    T::from_slice(v, shape, &CpuDevice::new()).unwrap()
}

fn v(t: &T) -> Vec<f64> {
    t.contiguous().unwrap().to_vec()
}

#[track_caller]
fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}: element {i} is {g}, expected {w}\ngot  {got:?}\nwant {want:?}"
        );
    }
}

fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// The position inside an axis of `n` that boundary mode `mode` reads for `i`.
fn fold(mut i: isize, n: isize, mode: BoundaryMode) -> Option<usize> {
    loop {
        if (0..n).contains(&i) {
            return Some(i as usize);
        }
        i = match mode {
            BoundaryMode::Constant(_) => return None,
            BoundaryMode::Nearest => i.clamp(0, n - 1),
            BoundaryMode::Wrap => i + if i < 0 { n } else { -n },
            BoundaryMode::Reflect => {
                if i < 0 {
                    -1 - i
                } else {
                    2 * n - 1 - i
                }
            }
            BoundaryMode::Mirror if n == 1 => 0,
            BoundaryMode::Mirror => {
                if i < 0 {
                    -i
                } else {
                    2 * n - 2 - i
                }
            }
        };
    }
}

const MODES: [BoundaryMode; 5] = [
    BoundaryMode::Reflect,
    BoundaryMode::Mirror,
    BoundaryMode::Nearest,
    BoundaryMode::Wrap,
    BoundaryMode::Constant(0.25),
];

/// Every element's window over a 2-D input, passed through `reduce`.
fn windowed(
    x: &[f64],
    (h, w): (usize, usize),
    (sh, sw): (usize, usize),
    mode: BoundaryMode,
    reduce: impl Fn(&mut Vec<f64>) -> f64,
) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 0..h as isize {
        for j in 0..w as isize {
            let mut window = Vec::new();
            for a in 0..sh as isize {
                for b in 0..sw as isize {
                    let row = fold(i + a - (sh / 2) as isize, h as isize, mode);
                    let col = fold(j + b - (sw / 2) as isize, w as isize, mode);
                    window.push(match (row, col, mode) {
                        (Some(r), Some(c), _) => x[r * w + c],
                        (_, _, BoundaryMode::Constant(value)) => value,
                        _ => unreachable!(),
                    });
                }
            }
            out.push(reduce(&mut window));
        }
    }
    out
}

#[test]
fn box_filters_read_the_window_around_each_element() {
    let (c, mut r) = (cpu(), Rng(1));
    for round in 0..200 {
        let (h, w) = (1 + r.below(7), 1 + r.below(7));
        let size = (1 + r.below(5), 1 + r.below(5));
        let mode = MODES[round % 5];
        let x = r.vec(h * w);
        let xt = t(&x, &[h, w]);
        let s = [size.0, size.1];
        let what = format!("{h}x{w} size {size:?} {mode:?}");

        let mean = |w: &mut Vec<f64>| w.iter().sum::<f64>() / w.len() as f64;
        let got = v(&c.uniform_filter(&xt, &s, mode).unwrap());
        let is_constant = matches!(mode, BoundaryMode::Constant(_));
        if !is_constant {
            close(
                &got,
                &windowed(&x, (h, w), size, mode, mean),
                1e-12,
                &format!("mean {what}"),
            );
        }
        let least = |w: &mut Vec<f64>| w.iter().copied().fold(f64::INFINITY, f64::min);
        close(
            &v(&c.minimum_filter(&xt, &s, mode).unwrap()),
            &windowed(&x, (h, w), size, mode, least),
            0.0,
            &format!("minimum {what}"),
        );
        let most = |w: &mut Vec<f64>| w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        close(
            &v(&c.maximum_filter(&xt, &s, mode).unwrap()),
            &windowed(&x, (h, w), size, mode, most),
            0.0,
            &format!("maximum {what}"),
        );
        let p = 100.0 * r.unit();
        let rank = |w: &mut Vec<f64>| {
            w.sort_by(f64::total_cmp);
            w[(p / 100.0 * (w.len() - 1) as f64).round() as usize]
        };
        close(
            &v(&c.percentile_filter(&xt, p, &s, mode).unwrap()),
            &windowed(&x, (h, w), size, mode, rank),
            0.0,
            &format!("percentile {what}"),
        );
    }
}

#[test]
fn derivative_filters_have_the_sign_of_the_slope() {
    let c = cpu();
    let x: Vec<f64> = (0..400).map(|i| 3.0 * (i % 20) as f64).collect();
    let xt = t(&x, &[20, 20]);
    let mid = 10 * 20 + 10;
    let g = v(&c
        .gaussian_filter(&xt, &[1.5, 1.5], &[0, 1], BoundaryMode::Nearest, 4.0)
        .unwrap());
    assert!((g[mid] - 3.0).abs() < 1e-3, "gaussian slope {}", g[mid]);
    let s = v(&c.sobel(&xt, 1).unwrap());
    assert!((s[mid] - 3.0 * 8.0).abs() < 1e-9, "sobel {}", s[mid]);
    let p = v(&c.prewitt(&xt, 1).unwrap());
    assert!((p[mid] - 3.0 * 6.0).abs() < 1e-9, "prewitt {}", p[mid]);
    let cube: Vec<f64> = (0..40).map(|i| f64::from(i - 20).powi(3)).collect();
    let cube = t(&cube, &[40]);
    for (order, want) in [(0, 0.0), (1, 3.0 * 2.25), (2, 0.0), (3, 6.0)] {
        let g = c.gaussian_filter(&cube, &[1.5], &[order], BoundaryMode::Nearest, 6.0);
        let g = v(&g.unwrap())[20];
        // The first derivative of a blurred cube is 3 * variance at its center.
        assert!((g - want).abs() < 1e-3, "order {order}: {g}");
    }
    let bowl: Vec<f64> = (0..400)
        .map(|i| ((i / 20) * (i / 20) + (i % 20) * (i % 20)) as f64)
        .collect();
    let bowl = t(&bowl, &[20, 20]);
    let l = v(&c.laplace(&bowl).unwrap());
    assert!((l[mid] - 4.0).abs() < 1e-9, "laplace {}", l[mid]);
    let l = v(&c.gaussian_laplace(&bowl, 1.0).unwrap());
    assert!((l[mid] - 4.0).abs() < 0.02, "gaussian laplace {}", l[mid]);
}

fn cluster_distance(x: &[f64], d: usize, a: &[usize], b: &[usize], method: LinkageMethod) -> f64 {
    let p = |i: usize| &x[i * d..(i + 1) * d];
    let pairs = || {
        a.iter()
            .flat_map(|&i| b.iter().map(move |&j| dist(p(i), p(j))))
    };
    let center = |s: &[usize]| -> Vec<f64> {
        (0..d)
            .map(|k| s.iter().map(|&i| x[i * d + k]).sum::<f64>() / s.len() as f64)
            .collect()
    };
    let (na, nb) = (a.len() as f64, b.len() as f64);
    match method {
        LinkageMethod::Single => pairs().fold(f64::INFINITY, f64::min),
        LinkageMethod::Complete => pairs().fold(0.0, f64::max),
        LinkageMethod::Average => pairs().sum::<f64>() / (na * nb),
        LinkageMethod::Centroid => dist(&center(a), &center(b)),
        LinkageMethod::Ward => (2.0 * na * nb / (na + nb)).sqrt() * dist(&center(a), &center(b)),
        _ => unreachable!(),
    }
}

#[test]
fn linkage_merges_the_nearest_clusters() {
    let (c, mut r) = (cpu(), Rng(2));
    let methods = [
        LinkageMethod::Single,
        LinkageMethod::Complete,
        LinkageMethod::Average,
        LinkageMethod::Centroid,
        LinkageMethod::Ward,
    ];
    for round in 0..250 {
        let method = methods[round % 5];
        let (n, d) = (2 + r.below(12), 1 + r.below(3));
        let x = r.vec(n * d);
        let link = c
            .linkage_from_data(&t(&x, &[n, d]), method, DistanceMetric::Euclidean)
            .unwrap();
        let rows = v(&link.z);

        // Replay: at every step no pair of clusters is nearer than the one merged.
        let mut sets: Vec<Option<Vec<usize>>> = (0..n).map(|i| Some(vec![i])).collect();
        for (step, row) in rows.chunks(4).enumerate() {
            let live: Vec<&Vec<usize>> = sets.iter().flatten().collect();
            let mut best = f64::INFINITY;
            for i in 0..live.len() {
                for j in 0..i {
                    best = best.min(cluster_distance(&x, d, live[i], live[j], method));
                }
            }
            close(
                &[row[2]],
                &[best],
                1e-9,
                &format!("{method:?} n={n} step {step}"),
            );
            let mut a = sets[row[0] as usize].take().expect("a live cluster");
            let b = sets[row[1] as usize].take().expect("a live cluster");
            assert!((cluster_distance(&x, d, &a, &b, method) - best).abs() < 1e-9);
            a.extend(b);
            assert_eq!(row[3] as usize, a.len());
            sets.push(Some(a));

            // Cutting here gives the clusters of this moment.
            let k = n - 1 - step;
            let labels: Vec<i64> = c
                .fcluster(&link, FClusterCriterion::MaxClust(k))
                .unwrap()
                .to_vec();
            let distinct: std::collections::BTreeSet<i64> = labels.iter().copied().collect();
            assert_eq!(distinct.len(), k);
            for set in sets.iter().flatten() {
                assert!(
                    set.iter().all(|&i| labels[i] == labels[set[0]]),
                    "{labels:?} {set:?}"
                );
            }
        }
        let mut leaves: Vec<i64> = c.leaves_list(&link).unwrap().to_vec();
        leaves.sort_unstable();
        assert_eq!(leaves, (0..n as i64).collect::<Vec<_>>());
    }
}

#[test]
fn cluster_scores_match_their_definitions() {
    let (c, mut r) = (cpu(), Rng(3));
    for _ in 0..100 {
        let (n, d) = (6 + r.below(10), 1 + r.below(3));
        let x = r.vec(n * d);
        // Labels with gaps, and some clusters of one.
        let labels: Vec<i64> = (0..n)
            .map(|i| [0, 3, 7, 40][if i < 3 { i } else { r.below(4) }])
            .collect();
        let (xt, lt) = (t(&x, &[n, d]), ti(&labels, &[n]));
        let p = |i: usize| &x[i * d..(i + 1) * d];
        let ids: std::collections::BTreeSet<i64> = labels.iter().copied().collect();
        let sets: Vec<Vec<usize>> = ids
            .iter()
            .map(|&l| (0..n).filter(|&i| labels[i] == l).collect())
            .collect();

        let mut want = vec![0.0; n];
        for (own, set) in sets.iter().enumerate() {
            for &i in set.iter().filter(|_| set.len() > 1) {
                let mean = |s: &[usize], m: usize| {
                    s.iter().map(|&j| dist(p(i), p(j))).sum::<f64>() / m as f64
                };
                let a = mean(set, set.len() - 1);
                let b = (0..sets.len())
                    .filter(|&o| o != own)
                    .map(|o| mean(&sets[o], sets[o].len()))
                    .fold(f64::INFINITY, f64::min);
                want[i] = (b - a) / a.max(b);
            }
        }
        let got = v(&c
            .silhouette_samples(&xt, &lt, DistanceMetric::Euclidean)
            .unwrap());
        close(&got, &want, 1e-6, "silhouette");

        let center = |s: &[usize]| -> Vec<f64> {
            (0..d)
                .map(|k| s.iter().map(|&i| x[i * d + k]).sum::<f64>() / s.len() as f64)
                .collect()
        };
        let all: Vec<usize> = (0..n).collect();
        let k = sets.len() as f64;
        let between: f64 = sets
            .iter()
            .map(|s| s.len() as f64 * dist(&center(s), &center(&all)).powi(2))
            .sum();
        let within: f64 = sets
            .iter()
            .flat_map(|s| s.iter().map(|&i| dist(p(i), &center(s)).powi(2)))
            .sum();
        close(
            &v(&c.calinski_harabasz_score(&xt, &lt).unwrap()),
            &[between / (k - 1.0) / (within / (n as f64 - k))],
            1e-6,
            "calinski",
        );
        let spread: Vec<f64> = sets
            .iter()
            .map(|s| s.iter().map(|&i| dist(p(i), &center(s))).sum::<f64>() / s.len() as f64)
            .collect();
        let worst = |i: usize| {
            (0..sets.len())
                .filter(|&j| j != i)
                .map(|j| (spread[i] + spread[j]) / dist(&center(&sets[i]), &center(&sets[j])))
                .fold(0.0, f64::max)
        };
        close(
            &v(&c.davies_bouldin_score(&xt, &lt).unwrap()),
            &[(0..sets.len()).map(worst).sum::<f64>() / k],
            1e-6,
            "davies-bouldin",
        );
    }
}

#[test]
fn label_agreement_scores() {
    let c = cpu();
    let score = |a: &[i64], b: &[i64]| {
        let (a, b) = (ti(a, &[a.len()]), ti(b, &[b.len()]));
        let h = c.homogeneity_completeness_v_measure(&a, &b).unwrap();
        [
            c.adjusted_rand_score(&a, &b)
                .unwrap()
                .item::<f64>()
                .unwrap(),
            c.normalized_mutual_info_score(&a, &b)
                .unwrap()
                .item::<f64>()
                .unwrap(),
            h.homogeneity.item::<f64>().unwrap(),
            h.completeness.item::<f64>().unwrap(),
        ]
    };
    // The same clusters under other names, also negative ones.
    close(
        &score(&[0, 0, 1, 1], &[9, 9, -1, -1]),
        &[1.0; 4],
        1e-12,
        "same",
    );
    // Values from scikit-learn's documentation.
    close(
        &score(&[0, 0, 1, 2], &[0, 0, 1, 1])[..1],
        &[4.0 / 7.0],
        1e-12,
        "rand",
    );
    close(
        &score(&[0, 0, 1, 1], &[0, 0, 1, 2]),
        &[4.0 / 7.0, 0.8, 1.0, 2.0 / 3.0],
        1e-12,
        "split",
    );
    // Nothing is split on either side, then on one side.
    close(
        &score(&[5, 5, 5], &[2, 2, 2]),
        &[1.0; 4],
        1e-12,
        "one cluster",
    );
    close(
        &score(&[0, 1, 0, 1], &[0, 0, 0, 0]),
        &[0.0, 0.0, 0.0, 1.0],
        1e-12,
        "no information",
    );
}

#[test]
fn region_measurements_ignore_the_background() {
    let (c, mut r) = (cpu(), Rng(4));
    for round in 0..60 {
        // 49 is a width whose reciprocal rounds down.
        let (h, w) = (
            1 + r.below(5),
            if round % 2 == 0 { 49 } else { 1 + r.below(6) },
        );
        let n = (h * w).min(3);
        let x: Vec<f64> = (0..h * w).map(|_| r.unit() + 0.1).collect();
        let l: Vec<i64> = (0..h * w).map(|_| r.below(5) as i64 - 1).collect();
        let (xt, lt) = (t(&x, &[h, w]), ti(&l, &[h, w]));
        let (mut sum, mut mean, mut com) = (vec![], vec![], vec![]);
        for label in 1..=n as i64 {
            let own: Vec<usize> = (0..h * w).filter(|&i| l[i] == label).collect();
            let s: f64 = own.iter().map(|&i| x[i]).sum();
            sum.push(s);
            mean.push(s / own.len().max(1) as f64);
            let safe = if s == 0.0 { 1.0 } else { s };
            com.push(own.iter().map(|&i| x[i] * (i / w) as f64).sum::<f64>() / safe);
            com.push(own.iter().map(|&i| x[i] * (i % w) as f64).sum::<f64>() / safe);
        }
        close(&v(&c.sum_labels(&xt, &lt, n).unwrap()), &sum, 1e-12, "sum");
        close(
            &v(&c.mean_labels(&xt, &lt, n).unwrap()),
            &mean,
            1e-12,
            "mean",
        );
        close(
            &v(&c.center_of_mass(&xt, &lt, n).unwrap()),
            &com,
            1e-12,
            "center of mass",
        );
    }
}

#[test]
fn convolution_matches_the_sum() {
    let (c, mut r) = (cpu(), Rng(5));
    for round in 0..150 {
        let mode = [ConvMode::Full, ConvMode::Same, ConvMode::Valid][round % 3];
        let (n, k) = (1 + r.below(12), 1 + r.below(6));
        let (x, y) = (r.vec(n), r.vec(k));
        let conv = |a: &[f64], b: &[f64]| {
            let mut full = vec![0.0; a.len() + b.len() - 1];
            for (i, p) in a.iter().enumerate() {
                for (j, q) in b.iter().enumerate() {
                    full[i + j] += p * q;
                }
            }
            full
        };
        let slice = |full: Vec<f64>| match mode {
            ConvMode::Full => full,
            ConvMode::Same => {
                let m = n.max(k);
                let start = (full.len() - m) / 2;
                full[start..start + m].to_vec()
            }
            ConvMode::Valid => full[n.min(k) - 1..n.max(k)].to_vec(),
        };
        let (xt, yt) = (t(&x, &[n]), t(&y, &[k]));
        let what = format!("{n} by {k} {mode:?}");
        close(
            &v(&c.convolve(&xt, &yt, mode).unwrap()),
            &slice(conv(&x, &y)),
            1e-10,
            &what,
        );
        let back: Vec<f64> = y.iter().rev().copied().collect();
        close(
            &v(&c.correlate(&xt, &yt, mode).unwrap()),
            &slice(conv(&x, &back)),
            1e-10,
            &what,
        );
    }
}

#[test]
fn distance_transforms_find_the_nearest_foreground() {
    let (c, mut r) = (cpu(), Rng(6));
    let metrics = [
        DistanceTransformMetric::Euclidean,
        DistanceTransformMetric::CityBlock,
        DistanceTransformMetric::Chessboard,
    ];
    for round in 0..90 {
        let (h, w) = (1 + r.below(8), 1 + r.below(8));
        let mut x: Vec<f64> = (0..h * w).map(|_| (r.below(4) == 0) as u8 as f64).collect();
        x[r.below(h * w)] = 1.0;
        let want: Vec<f64> = (0..h * w)
            .map(|i| {
                (0..h * w)
                    .filter(|&j| x[j] == 1.0)
                    .map(|j| {
                        let a = (i / w).abs_diff(j / w) as f64;
                        let b = (i % w).abs_diff(j % w) as f64;
                        match round % 3 {
                            0 => a.hypot(b),
                            1 => a + b,
                            _ => a.max(b),
                        }
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let got = v(&c
            .distance_transform(&t(&x, &[h, w]), metrics[round % 3])
            .unwrap());
        close(
            &got,
            &want,
            1e-12,
            &format!("{h}x{w} {:?}", metrics[round % 3]),
        );
    }
}

#[test]
fn trees_find_the_nearest_points() {
    let (c, mut r) = (cpu(), Rng(7));
    for _ in 0..80 {
        let (n, d, m) = (1 + r.below(60), 1 + r.below(4), 1 + r.below(5));
        let k = 1 + r.below(n.min(6));
        let (p, q) = (r.vec(n * d), r.vec(m * d));
        let mut want = Vec::new();
        for i in 0..m {
            let mut all: Vec<f64> = (0..n)
                .map(|j| dist(&q[i * d..(i + 1) * d], &p[j * d..(j + 1) * d]))
                .collect();
            all.sort_by(f64::total_cmp);
            want.extend_from_slice(&all[..k]);
        }
        let (pt, qt) = (t(&p, &[n, d]), t(&q, &[m, d]));
        let what = format!("{n} points in {d}-D, k={k}");
        let kd = c.kdtree_build(&pt, KDTreeOptions::default()).unwrap();
        close(
            &v(&c.kdtree_query(&kd, &qt, k).unwrap().distances),
            &want,
            1e-9,
            &format!("kd {what}"),
        );
        let ball = c.balltree_build(&pt, BallTreeOptions::default()).unwrap();
        close(
            &v(&c.balltree_query(&ball, &qt, k).unwrap().distances),
            &want,
            1e-9,
            &format!("ball {what}"),
        );
    }
}

#[test]
fn grey_morphology_reads_the_window() {
    let (c, mut r) = (cpu(), Rng(8));
    for _ in 0..60 {
        let (h, w) = (1 + r.below(7), 1 + r.below(7));
        let s = (1 + 2 * r.below(3), 1 + 2 * r.below(3));
        let x = r.vec(h * w);
        let xt = t(&x, &[h, w]);
        let mode = BoundaryMode::Nearest;
        let least = |w: &mut Vec<f64>| w.iter().copied().fold(f64::INFINITY, f64::min);
        let most = |w: &mut Vec<f64>| w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let what = format!("{h}x{w} size {s:?}");
        close(
            &v(&c.grey_erosion(&xt, &[s.0, s.1]).unwrap()),
            &windowed(&x, (h, w), s, mode, least),
            0.0,
            &what,
        );
        close(
            &v(&c.grey_dilation(&xt, &[s.0, s.1]).unwrap()),
            &windowed(&x, (h, w), s, mode, most),
            0.0,
            &what,
        );
    }
}

#[test]
fn labels_number_the_connected_regions() {
    let (c, mut r) = (cpu(), Rng(9));
    for round in 0..80 {
        let (h, w) = (1 + r.below(9), 1 + r.below(9));
        let x: Vec<f64> = (0..h * w).map(|_| (r.below(2) > 0) as u8 as f64).collect();
        let full = round % 2 == 0;
        let shape = if full {
            StructuringElement::Full
        } else {
            StructuringElement::Cross
        };
        let (labels, count) = c.label(&t(&x, &[h, w]), shape).unwrap();
        let labels = v(&labels);
        let mut group = vec![0usize; h * w];
        let mut groups = 0;
        for start in 0..h * w {
            if x[start] == 0.0 || group[start] > 0 {
                continue;
            }
            groups += 1;
            let mut stack = vec![start];
            while let Some(i) = stack.pop() {
                if group[i] > 0 {
                    continue;
                }
                group[i] = groups;
                stack.extend((0..h * w).filter(|&j| {
                    let (a, b) = ((i / w).abs_diff(j / w), (i % w).abs_diff(j % w));
                    x[j] > 0.0 && a <= 1 && b <= 1 && (full || a + b == 1)
                }));
            }
        }
        assert_eq!(count, groups, "{h}x{w} full={full}");
        let want: Vec<f64> = group.iter().map(|&g| g as f64).collect();
        close(&labels, &want, 0.0, "labels in scan order");
    }
}

#[test]
fn points_outside_the_image_take_the_fill_value() {
    let c = cpu();
    let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let at = t(
        &[0.0, 0.5, -1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 1.5, 1.0],
        &[2, 5],
    );
    let got = v(&c
        .map_coordinates(&x, &at, InterpolationOrder::Linear, -7.0)
        .unwrap());
    close(&got, &[1.0, 2.5, -7.0, -7.0, 4.0], 1e-12, "linear");
    let got = v(&c
        .map_coordinates(&x, &at, InterpolationOrder::Nearest, -7.0)
        .unwrap());
    close(
        &[got[0], got[2], got[3], got[4]],
        &[1.0, -7.0, -7.0, 4.0],
        1e-12,
        "nearest",
    );
    let got = v(&c
        .shift(&x, &[1.0, 0.0], InterpolationOrder::Linear, 9.0)
        .unwrap());
    close(&got, &[9.0, 9.0, 1.0, 2.0], 1e-12, "shift");
}

#[test]
fn median_and_extrema_match_their_definitions() {
    let (c, mut r) = (cpu(), Rng(10));
    for _ in 0..80 {
        let n = 1 + r.below(12);
        let k = 1 + 2 * r.below(3);
        let x = r.vec(n);
        let xt = t(&x, &[n]);
        let want: Vec<f64> = (0..n)
            .map(|i| {
                let mut w = x[i.saturating_sub(k / 2)..(i + k / 2 + 1).min(n)].to_vec();
                w.sort_by(f64::total_cmp);
                (w[w.len() / 2] + w[(w.len() - 1) / 2]) / 2.0
            })
            .collect();
        close(
            &v(&c.medfilt(&xt, k).unwrap()),
            &want,
            1e-12,
            &format!("medfilt {n} {k}"),
        );
        let order = 1 + r.below(3);
        let want: Vec<usize> = (0..n)
            .filter(|&i| {
                (1..=order).all(|o| (i < o || x[i] > x[i - o]) && (i + o >= n || x[i] > x[i + o]))
            })
            .collect();
        let got = c.argrelmax(&xt, order, ExtremumMode::Clip).unwrap().indices;
        assert_eq!(got, want);
    }
}
