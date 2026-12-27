//! Graph algorithms against an exhaustive answer on small random graphs.

use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};
use solvr::graph::*;

type T = Tensor<CpuRuntime>;
type Graph = GraphData<CpuRuntime>;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

fn cpu() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn v(t: &T) -> Vec<f64> {
    t.contiguous().unwrap().to_vec()
}

fn vi(t: &T) -> Vec<i64> {
    t.contiguous().unwrap().to_vec()
}

fn near(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() < 1e-9 * (1.0 + b.abs())
}

/// Edges `(from, to, weight)` of a random graph, each pair at most once.
fn edges(r: &mut Rng, n: usize, directed: bool) -> Vec<(usize, usize, f64)> {
    let mut out = vec![];
    for i in 0..n {
        for j in 0..n {
            if i != j && (directed || i < j) && r.below(100) < 38 {
                out.push((i, j, (1 + r.below(9)) as f64));
            }
        }
    }
    out
}

fn graph(edges: &[(usize, usize, f64)], n: usize, directed: bool) -> Graph {
    let from: Vec<i64> = edges.iter().map(|e| e.0 as i64).collect();
    let to: Vec<i64> = edges.iter().map(|e| e.1 as i64).collect();
    let w: Vec<f64> = edges.iter().map(|e| e.2).collect();
    Graph::from_edge_list(&from, &to, Some(&w), n, directed, &CpuDevice::new()).unwrap()
}

/// The weight matrix, infinite where there is no edge.
fn weights(edges: &[(usize, usize, f64)], n: usize, directed: bool) -> Vec<Vec<f64>> {
    let mut w = vec![vec![f64::INFINITY; n]; n];
    for &(i, j, x) in edges {
        w[i][j] = x;
        if !directed {
            w[j][i] = x;
        }
    }
    w
}

#[allow(clippy::needless_range_loop)]
fn distances(w: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut d = w.to_vec();
    (0..d.len()).for_each(|i| d[i][i] = 0.0);
    for k in 0..d.len() {
        for i in 0..d.len() {
            for j in 0..d.len() {
                d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
            }
        }
    }
    d
}

#[track_caller]
fn check_paths(what: &str, w: &[Vec<f64>], source: usize, want: &[f64], got: &[f64], pred: &[i64]) {
    for j in 0..want.len() {
        assert!(
            near(got[j], want[j]),
            "{what} from {source}: {got:?}, expected {want:?}\n{w:?}"
        );
        if j == source || want[j].is_infinite() {
            assert_eq!(pred[j], -1, "{what}: {j} has no predecessor");
        } else {
            let p = pred[j] as usize;
            assert!(
                near(want[p] + w[p][j], want[j]),
                "{what}: predecessor of {j} is {p}\n{w:?}"
            );
        }
    }
}

#[test]
fn shortest_paths_are_shortest() {
    let (c, mut r) = (cpu(), Rng(1));
    for round in 0..150 {
        let (n, directed) = (1 + r.below(7), round % 2 == 0);
        let e = edges(&mut r, n, directed);
        let (g, w) = (graph(&e, n, directed), weights(&e, n, directed));
        let want = distances(&w);
        for s in 0..n {
            let p = c.dijkstra(&g, s).unwrap();
            check_paths(
                "dijkstra",
                &w,
                s,
                &want[s],
                &v(&p.distances),
                &vi(&p.predecessors),
            );
            let p = c.bellman_ford(&g, s).unwrap();
            check_paths(
                "bellman ford",
                &w,
                s,
                &want[s],
                &v(&p.distances),
                &vi(&p.predecessors),
            );
            for goal in 0..n {
                // Half the true distance never overestimates.
                let guess: Vec<f64> = (0..n)
                    .map(|i| {
                        if want[i][goal].is_finite() {
                            want[i][goal] / 2.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let guess = T::from_slice(&guess, &[n], &CpuDevice::new()).unwrap();
                let p = c.astar(&g, s, goal, &guess).unwrap();
                assert!(
                    near(p.distance, want[s][goal]),
                    "astar {s} to {goal}: {} {}",
                    p.distance,
                    want[s][goal]
                );
                let path = vi(&p.path);
                if want[s][goal].is_finite() {
                    assert_eq!((path[0], path[path.len() - 1]), (s as i64, goal as i64));
                    let length: f64 = path
                        .windows(2)
                        .map(|p| w[p[0] as usize][p[1] as usize])
                        .sum();
                    assert!(near(length, want[s][goal]), "astar path {path:?}");
                } else {
                    assert!(path.is_empty());
                }
            }
        }
        for (what, p) in [
            ("floyd warshall", c.floyd_warshall(&g)),
            ("johnson", c.johnson(&g)),
        ] {
            let p = p.unwrap();
            let (d, pred) = (v(&p.distances), vi(&p.predecessors));
            for s in 0..n {
                check_paths(what, &w, s, &want[s], &d[s * n..][..n], &pred[s * n..][..n]);
            }
        }
    }
}

#[test]
fn negative_edges_and_cycles() {
    let (c, mut r) = (cpu(), Rng(2));
    for _ in 0..100 {
        let n = 2 + r.below(6);
        // Weights shifted by a potential: no negative cycle, some negative edges.
        let h: Vec<f64> = (0..n).map(|_| r.below(9) as f64).collect();
        let e: Vec<_> = edges(&mut r, n, true)
            .into_iter()
            .map(|(i, j, w)| (i, j, w + h[i] - h[j]))
            .collect();
        let (g, w) = (graph(&e, n, true), weights(&e, n, true));
        let want = distances(&w);
        for (what, p) in [
            ("floyd warshall", c.floyd_warshall(&g)),
            ("johnson", c.johnson(&g)),
        ] {
            let p = p.unwrap();
            let (d, pred) = (v(&p.distances), vi(&p.predecessors));
            for s in 0..n {
                check_paths(what, &w, s, &want[s], &d[s * n..][..n], &pred[s * n..][..n]);
            }
        }
        for (s, want) in want.iter().enumerate() {
            let p = c.bellman_ford(&g, s).unwrap();
            check_paths(
                "bellman ford",
                &w,
                s,
                want,
                &v(&p.distances),
                &vi(&p.predecessors),
            );
        }
    }
    let cycle = graph(&[(0, 1, 1.0), (1, 2, -3.0), (2, 0, 1.0)], 3, true);
    assert!(c.bellman_ford(&cycle, 0).is_err());
    assert!(c.johnson(&cycle).is_err());
    assert!(c.floyd_warshall(&cycle).is_err());
    let negative = graph(&[(0, 1, 2.0), (0, 2, 3.0), (2, 1, -2.0)], 3, true);
    assert!(
        c.dijkstra(&negative, 0).is_err(),
        "dijkstra cannot use a negative edge"
    );
}

#[test]
fn components_join_what_is_reachable() {
    let (c, mut r) = (cpu(), Rng(3));
    for _ in 0..150 {
        let n = 1 + r.below(8);
        let mut e = edges(&mut r, n, true);
        e.retain(|_| r.below(2) == 0);
        let both =
            |labels: Vec<i64>, count: usize, joined: &dyn Fn(usize, usize) -> bool, what: &str| {
                let distinct: std::collections::HashSet<_> = labels.iter().collect();
                assert_eq!(distinct.len(), count, "{what} {labels:?}");
                for i in 0..n {
                    assert!((0..n as i64).contains(&labels[i]), "{what} {labels:?}");
                    for j in 0..n {
                        assert_eq!(
                            labels[i] == labels[j],
                            joined(i, j),
                            "{what} {i} {j} {labels:?} {e:?}"
                        );
                    }
                }
            };
        let d = distances(&weights(&e, n, true));
        let strong = c
            .strongly_connected_components(&graph(&e, n, true))
            .unwrap();
        both(
            vi(&strong.labels),
            strong.num_components,
            &|i, j| (d[i][j] + d[j][i]).is_finite(),
            "strong",
        );
        assert_eq!(
            c.is_strongly_connected(&graph(&e, n, true)).unwrap(),
            strong.num_components == 1
        );

        let u = distances(&weights(&e, n, false));
        // The weak components of the directed graph are those of the undirected one.
        let pairs: Vec<_> = e
            .iter()
            .filter(|a| a.0 < a.1 || !e.iter().any(|b| (b.0, b.1) == (a.1, a.0)))
            .copied()
            .collect();
        for (g, what) in [
            (graph(&pairs, n, false), "undirected"),
            (graph(&e, n, true), "weak"),
        ] {
            let weak = c.connected_components(&g).unwrap();
            both(
                vi(&weak.labels),
                weak.num_components,
                &|i, j| u[i][j].is_finite(),
                what,
            );
            assert_eq!(c.is_connected(&g).unwrap(), weak.num_components == 1);
        }
    }
}

#[test]
fn spanning_trees_are_minimal() {
    let (c, mut r) = (cpu(), Rng(4));
    for _ in 0..150 {
        let n = 1 + r.below(6);
        let e = edges(&mut r, n, false);
        let tree = c.minimum_spanning_tree(&graph(&e, n, false)).unwrap();
        let parts = |chosen: &[(usize, usize, f64)]| {
            let d = distances(&weights(chosen, n, false));
            (0..n)
                .filter(|&i| (0..i).all(|j| d[i][j].is_infinite()))
                .count()
        };
        let need = n - parts(&e);
        let mut best = f64::INFINITY;
        for pick in 0u32..1 << e.len() {
            if pick.count_ones() as usize == need {
                let chosen: Vec<_> = (0..e.len())
                    .filter(|i| pick >> i & 1 == 1)
                    .map(|i| e[i])
                    .collect();
                if parts(&chosen) == n - need {
                    best = best.min(chosen.iter().map(|e| e.2).sum());
                }
            }
        }
        let w = v(&tree.weights);
        assert_eq!(w.len(), need);
        assert!(
            near(tree.total_weight, best) && near(w.iter().sum(), best),
            "{} {best} {e:?}",
            tree.total_weight
        );
        let chosen: Vec<_> = vi(&tree.sources)
            .iter()
            .zip(vi(&tree.targets))
            .zip(&w)
            .map(|((&i, j), &w)| (i as usize, j as usize, w))
            .collect();
        assert_eq!(parts(&chosen), n - need, "the tree joins every part");
        let all = weights(&e, n, false);
        assert!(
            chosen.iter().all(|&(i, j, w)| all[i][j] == w),
            "the tree is made of edges"
        );
    }
}

#[test]
fn flows_are_as_large_as_the_smallest_cut() {
    let (c, mut r) = (cpu(), Rng(5));
    for _ in 0..200 {
        let n = 2 + r.below(5);
        let e = edges(&mut r, n, true);
        let w = weights(&e, n, true);
        let capacity = |i: usize, j: usize| if w[i][j].is_finite() { w[i][j] } else { 0.0 };
        let (s, t) = (0, n - 1);
        let mut cut = f64::INFINITY;
        for side in 0u32..1 << n {
            if side >> s & 1 == 1 && side >> t & 1 == 0 {
                let across = |i: usize, j: usize| side >> i & 1 == 1 && side >> j & 1 == 0;
                cut = cut.min(e.iter().filter(|e| across(e.0, e.1)).map(|e| e.2).sum());
            }
        }
        let g = graph(&e, n, true);
        let options = MinCostFlowOptions {
            costs: None,
            max_flow: None,
        };
        for (what, f) in [
            ("max flow", c.max_flow(&g, s, t)),
            ("min cost flow", c.min_cost_flow(&g, s, t, &options)),
        ] {
            let f = f.unwrap();
            assert!(
                near(f.max_flow, cut),
                "{what} {} cut {cut} {e:?}",
                f.max_flow
            );
            let x = v(&f.flow);
            assert_eq!(x.len(), n * n, "{what}");
            for i in 0..n {
                for j in 0..n {
                    let one = x[i * n + j];
                    assert!(
                        (0.0..=capacity(i, j) + 1e-9).contains(&one),
                        "{what} {i} {j}: {one} of {} {e:?}",
                        capacity(i, j)
                    );
                }
                let net: f64 = (0..n).map(|j| x[i * n + j] - x[j * n + i]).sum();
                let want = if i == s {
                    cut
                } else if i == t {
                    -cut
                } else {
                    0.0
                };
                assert!(
                    near(net, want),
                    "{what}: node {i} sends {net}, expected {want}, {e:?}"
                );
            }
        }
    }
}

#[test]
fn centralities_match_their_definitions() {
    let (c, mut r) = (cpu(), Rng(6));
    for round in 0..150 {
        let (n, directed) = (3 + r.below(5), round % 2 == 0);
        let e: Vec<_> = edges(&mut r, n, directed)
            .into_iter()
            .map(|e| (e.0, e.1, 1.0))
            .collect();
        let g = graph(&e, n, directed);
        let w = weights(&e, n, directed);
        let d = distances(&w);
        let close = |got: Vec<f64>, want: Vec<f64>, tol: f64, what: &str| {
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() < tol,
                    "{what} directed {directed}: {got:?}, expected {want:?} {e:?}"
                );
            }
        };

        // Shortest paths from s to t, counted along the way.
        let count = |s: usize, t: usize| -> f64 {
            fn walk(d: &[Vec<f64>], w: &[Vec<f64>], at: usize, t: usize) -> f64 {
                if at == t {
                    return 1.0;
                }
                (0..d.len())
                    .filter(|&k| w[at][k].is_finite() && 1.0 + d[k][t] == d[at][t])
                    .map(|k| walk(d, w, k, t))
                    .sum()
            }
            if d[s][t].is_finite() {
                walk(&d, &w, s, t)
            } else {
                0.0
            }
        };
        let pairs = ((n - 1) * (n - 2)) as f64;
        let mut between = vec![0.0; n];
        for s in 0..n {
            for t in (0..n).filter(|&t| t != s && d[s][t].is_finite()) {
                for m in (0..n).filter(|&m| m != s && m != t && d[s][m] + d[m][t] == d[s][t]) {
                    between[m] += count(s, m) * count(m, t) / count(s, t);
                }
            }
        }
        close(
            v(&c.betweenness_centrality(&g, true).unwrap()),
            between.iter().map(|b| b / pairs).collect(),
            1e-9,
            "betweenness",
        );
        let half = if directed { 1.0 } else { 2.0 };
        close(
            v(&c.betweenness_centrality(&g, false).unwrap()),
            between.iter().map(|b| b / half).collect(),
            1e-9,
            "raw betweenness",
        );

        if d.iter().flatten().all(|d| d.is_finite()) {
            let want = d
                .iter()
                .map(|d| (n - 1) as f64 / d.iter().sum::<f64>())
                .collect();
            close(
                v(&c.closeness_centrality(&g).unwrap()),
                want,
                1e-9,
                "closeness",
            );
        }
        if !directed {
            let degree = w
                .iter()
                .map(|w| w.iter().filter(|w| w.is_finite()).count() as f64 / (n - 1) as f64)
                .collect();
            close(v(&c.degree_centrality(&g).unwrap()), degree, 1e-9, "degree");
        }

        // A node without a way out gives its rank to every node.
        let mut rank = vec![1.0 / n as f64; n];
        for _ in 0..2000 {
            let mut next = vec![0.15 / n as f64; n];
            for i in 0..n {
                let out: Vec<usize> = (0..n).filter(|&j| w[i][j].is_finite()).collect();
                let to = if out.is_empty() {
                    (0..n).collect()
                } else {
                    out
                };
                to.iter()
                    .for_each(|&j| next[j] += 0.85 * rank[i] / to.len() as f64);
            }
            rank = next;
        }
        let options = PageRankOptions {
            damping: 0.85,
            max_iter: 1000,
            tol: 1e-12,
        };
        close(
            v(&c.pagerank(&g, &options).unwrap()),
            rank,
            1e-8,
            "pagerank",
        );
    }
}

#[test]
fn cheapest_flows_are_cheapest() {
    let (c, mut r) = (cpu(), Rng(7));
    for _ in 0..200 {
        let n = 3 + r.below(2);
        let mut e = edges(&mut r, n, true);
        e.iter_mut().for_each(|e| e.2 = (1 + r.below(2)) as f64);
        e.truncate(8);
        let costs: Vec<f64> = (0..n * n).map(|_| r.below(6) as f64).collect();
        let g = graph(&e, n, true);
        // Every whole flow on every edge, by counting in mixed radix.
        let mut best = std::collections::BTreeMap::<i64, f64>::new();
        let mut x = vec![0i64; e.len()];
        'all: loop {
            let mut net = vec![0i64; n];
            for (x, e) in x.iter().zip(&e) {
                net[e.0] += x;
                net[e.1] -= x;
            }
            if net[0] >= 0 && net[1..n - 1].iter().all(|&x| x == 0) {
                let cost: f64 = x
                    .iter()
                    .zip(&e)
                    .map(|(&x, e)| x as f64 * costs[e.0 * n + e.1])
                    .sum();
                let least = best.entry(net[0]).or_insert(f64::INFINITY);
                *least = least.min(cost);
            }
            for i in 0..=x.len() {
                if i == x.len() {
                    break 'all;
                }
                if x[i] < e[i].2 as i64 {
                    x[i] += 1;
                    break;
                }
                x[i] = 0;
            }
        }
        for (&flow, &cost) in &best {
            let options = MinCostFlowOptions {
                costs: Some(costs.clone()),
                max_flow: Some(flow as f64),
            };
            let f = c.min_cost_flow(&g, 0, n - 1, &options).unwrap();
            assert!(near(f.max_flow, flow as f64), "{} {flow}", f.max_flow);
            assert!(
                near(f.total_cost.unwrap(), cost),
                "flow {flow}: cost {:?}, cheapest {cost} {e:?} {costs:?}",
                f.total_cost
            );
        }
        let most = *best.keys().last().unwrap() as f64;
        let options = MinCostFlowOptions {
            costs: Some(costs),
            max_flow: None,
        };
        assert!(near(
            c.min_cost_flow(&g, 0, n - 1, &options).unwrap().max_flow,
            most
        ));
    }
}
