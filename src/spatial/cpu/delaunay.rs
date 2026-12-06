//! CPU implementation of Delaunay triangulation.

use crate::spatial::impl_generic::{
    delaunay_find_simplex_impl, delaunay_impl, delaunay_vertex_neighbors_impl,
};
use crate::spatial::traits::delaunay::{Delaunay, DelaunayAlgorithms};
use numr::error::Result;
use numr::runtime::cpu::{CpuClient, CpuRuntime};
use numr::tensor::Tensor;

impl DelaunayAlgorithms<CpuRuntime> for CpuClient {
    fn delaunay(&self, points: &Tensor<CpuRuntime>) -> Result<Delaunay<CpuRuntime>> {
        delaunay_impl(self, points)
    }

    fn delaunay_find_simplex(
        &self,
        tri: &Delaunay<CpuRuntime>,
        query: &Tensor<CpuRuntime>,
    ) -> Result<Tensor<CpuRuntime>> {
        delaunay_find_simplex_impl(self, tri, query)
    }

    fn delaunay_vertex_neighbors(
        &self,
        tri: &Delaunay<CpuRuntime>,
    ) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
        delaunay_vertex_neighbors_impl(self, tri)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spatial::impl_generic::{incircle, orient2d};
    use numr::dtype::DType;
    use numr::runtime::cpu::CpuDevice;
    use std::time::Instant;

    fn setup() -> (CpuClient, CpuDevice) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (client, device)
    }

    fn verify_delaunay_mesh(
        pts: &[f64],
        tri: &Delaunay<CpuRuntime>,
        expected_unique: usize,
    ) -> Result<()> {
        let n = tri.points.shape()[0];
        let n_tris = tri.simplices.shape()[0];
        let simplices = tri.simplices.contiguous()?.try_to_vec::<i64>()?;
        let neighbors = tri.neighbors.contiguous()?.try_to_vec::<i64>()?;
        let v2s = tri.vertex_to_simplex.contiguous()?.try_to_vec::<i64>()?;
        let hull = tri.convex_hull.contiguous()?.try_to_vec::<i64>()?;

        assert_eq!(tri.simplices.shape(), &[n_tris, 3]);
        assert_eq!(tri.neighbors.shape(), &[n_tris, 3]);
        assert_eq!(v2s.len(), n);

        let mut int_edges_twice = 0usize;
        let mut bnd_edges = 0usize;

        for t in 0..n_tris {
            let v = [
                simplices[t * 3] as usize,
                simplices[t * 3 + 1] as usize,
                simplices[t * 3 + 2] as usize,
            ];
            let p0 = [pts[v[0] * 2], pts[v[0] * 2 + 1]];
            let p1 = [pts[v[1] * 2], pts[v[1] * 2 + 1]];
            let p2 = [pts[v[2] * 2], pts[v[2] * 2 + 1]];
            assert!(
                orient2d(p0, p1, p2) > 0.0,
                "triangle {t} is inverted or degenerate: {v:?}"
            );

            for k in 0..3 {
                let nbr = neighbors[t * 3 + k];
                if nbr < 0 {
                    assert_eq!(nbr, -1);
                    bnd_edges += 1;
                } else {
                    int_edges_twice += 1;
                    let nt = nbr as usize;
                    assert!(nt < n_tris && nt != t);
                    let u = v[(k + 1) % 3];
                    let w = v[(k + 2) % 3];

                    let nv = [
                        simplices[nt * 3] as usize,
                        simplices[nt * 3 + 1] as usize,
                        simplices[nt * 3 + 2] as usize,
                    ];
                    let mut back = None;
                    for nk in 0..3 {
                        if neighbors[nt * 3 + nk] == t as i64
                            && nv[(nk + 1) % 3] == w
                            && nv[(nk + 2) % 3] == u
                        {
                            back = Some(nk);
                            break;
                        }
                    }
                    let nk = back.unwrap_or(usize::MAX);
                    assert!(
                        nk < 3,
                        "neighbor symmetry broken between tri {t} (edge {u}->{w}) and tri {nt}"
                    );

                    // Delaunay empty-circle check on interior edge
                    let opp_v = nv[nk];
                    let p_opp = [pts[opp_v * 2], pts[opp_v * 2 + 1]];
                    assert!(
                        incircle(p0, p1, p2, p_opp) <= 0.0,
                        "Delaunay incircle violated between tri {t} and tri {nt}"
                    );
                }
            }
        }

        assert_eq!(int_edges_twice % 2, 0);
        let total_edges = int_edges_twice / 2 + bnd_edges;
        assert_eq!(
            bnd_edges,
            hull.len(),
            "hull vertex count != boundary edge count"
        );
        assert_eq!(
            expected_unique as isize - total_edges as isize + n_tris as isize,
            1,
            "Euler-Poincare V - E + T != 1 (V={expected_unique}, E={total_edges}, T={n_tris})"
        );
        assert_eq!(n_tris, 2 * expected_unique - 2 - bnd_edges);

        // Verify vertex_to_simplex references valid triangles containing each referenced vertex
        let mut referenced_count = 0usize;
        for (vi, &ti) in v2s.iter().enumerate() {
            if ti >= 0 {
                referenced_count += 1;
                let t = ti as usize;
                assert!(t < n_tris);
                let has_v = simplices[t * 3] == vi as i64
                    || simplices[t * 3 + 1] == vi as i64
                    || simplices[t * 3 + 2] == vi as i64;
                assert!(has_v, "vertex_to_simplex[{vi}] = {t} does not contain {vi}");
            }
        }
        assert_eq!(referenced_count, expected_unique);

        Ok(())
    }

    #[test]
    fn test_delaunay_square() -> Result<()> {
        let (client, device) = setup();

        let points = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            &[4, 2],
            &device,
        )?;

        let tri = client.delaunay(&points)?;

        assert_eq!(tri.simplices.shape()[0], 2);
        assert_eq!(tri.simplices.shape()[1], 3);
        verify_delaunay_mesh(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], &tri, 4)?;
        Ok(())
    }

    #[test]
    fn test_delaunay_find_simplex() -> Result<()> {
        let (client, device) = setup();

        let points = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            &[4, 2],
            &device,
        )?;

        let tri = client.delaunay(&points)?;

        let query = Tensor::<CpuRuntime>::from_slice(
            &[0.5, 0.5, 0.25, 0.25, 0.75, 0.75, -0.5, 0.5, 1.5, 0.5],
            &[5, 2],
            &device,
        )?;

        let result = client.delaunay_find_simplex(&tri, &query)?;
        let indices: Vec<i64> = result.try_to_vec()?;

        assert!(indices[0] >= 0);
        assert!(indices[1] >= 0);
        assert!(indices[2] >= 0);
        assert_eq!(indices[3], -1);
        assert_eq!(indices[4], -1);
        Ok(())
    }

    #[test]
    fn test_delaunay_vertex_neighbors() -> Result<()> {
        let (client, device) = setup();

        let points = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            &[4, 2],
            &device,
        )?;

        let tri = client.delaunay(&points)?;
        let (_indices, indptr) = client.delaunay_vertex_neighbors(&tri)?;

        assert_eq!(indptr.shape()[0], 5);

        let indptr_data: Vec<i64> = indptr.try_to_vec()?;
        for i in 0..4 {
            assert!(indptr_data[i + 1] > indptr_data[i]);
        }
        Ok(())
    }

    #[test]
    fn test_delaunay_convex_hull() -> Result<()> {
        let (client, device) = setup();

        let points =
            Tensor::<CpuRuntime>::from_slice(&[0.0, 0.0, 1.0, 0.0, 0.5, 1.0], &[3, 2], &device)?;

        let tri = client.delaunay(&points)?;

        assert_eq!(tri.convex_hull.shape()[0], 3);
        Ok(())
    }

    #[test]
    fn test_delaunay_cocircular_grid() -> Result<()> {
        let (client, device) = setup();

        // 25x25 regular integer grid: highly cocircular + collinear boundary points
        let side = 25usize;
        let mut pts = Vec::with_capacity(side * side * 2);
        for y in 0..side {
            for x in 0..side {
                pts.push(x as f64);
                pts.push(y as f64);
            }
        }
        let n = side * side;
        let points = Tensor::<CpuRuntime>::from_slice(&pts, &[n, 2], &device)?;
        let tri = client.delaunay(&points)?;

        assert_eq!(tri.simplices.shape()[0], 2 * (side - 1) * (side - 1));
        assert_eq!(tri.convex_hull.shape()[0], 4 * (side - 1));
        verify_delaunay_mesh(&pts, &tri, n)?;

        // Query cell centers, boundary midpoints, vertices, and outside points
        let mut q_pts = Vec::new();
        for y in 0..(side - 1) {
            for x in 0..(side - 1) {
                q_pts.push(x as f64 + 0.5);
                q_pts.push(y as f64 + 0.5);
            }
        }
        let n_in = q_pts.len() / 2;
        q_pts.extend_from_slice(&[0.0, 12.5, 24.0, 12.5, 12.5, 0.0, 12.5, 24.0]);
        let n_bnd = 4usize;
        q_pts.extend_from_slice(&[-0.01, 12.0, 24.01, 12.0, 12.0, -0.01, 12.0, 24.01]);

        let queries = Tensor::<CpuRuntime>::from_slice(&q_pts, &[q_pts.len() / 2, 2], &device)?;
        let found = client
            .delaunay_find_simplex(&tri, &queries)?
            .try_to_vec::<i64>()?;
        let simplices = tri.simplices.try_to_vec::<i64>()?;

        for (qi, &si) in found.iter().enumerate() {
            if qi < n_in + n_bnd {
                assert!(si >= 0, "expected interior/boundary query {qi} inside mesh");
                let s = si as usize;
                let q = [q_pts[qi * 2], q_pts[qi * 2 + 1]];
                let a = simplices[s * 3] as usize;
                let b = simplices[s * 3 + 1] as usize;
                let c = simplices[s * 3 + 2] as usize;
                let pa = [pts[a * 2], pts[a * 2 + 1]];
                let pb = [pts[b * 2], pts[b * 2 + 1]];
                let pc = [pts[c * 2], pts[c * 2 + 1]];
                assert!(orient2d(pa, pb, q) >= 0.0);
                assert!(orient2d(pb, pc, q) >= 0.0);
                assert!(orient2d(pc, pa, q) >= 0.0);
            } else {
                assert_eq!(si, -1, "expected outside query {qi} to return -1");
            }
        }
        Ok(())
    }

    #[test]
    fn test_delaunay_collinear_boundary_and_duplicates() -> Result<()> {
        let (client, device) = setup();

        // Start with many collinear points, collinear edges on all 4 sides, interior points, and duplicates
        let pts = vec![
            0.0, 0.0, 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0, 0.0, 10.0, 0.0, 10.0, 5.0, 10.0, 10.0,
            5.0, 10.0, 0.0, 10.0, 0.0, 5.0, // Interior points
            3.0, 3.0, 7.0, 4.0, 5.0, 7.0, // Collinear midpoint inserted later
            5.0, 0.0, // Exact duplicate of (0.0, 0.0) and (5.0, 7.0)
            0.0, 0.0, 5.0, 7.0,
        ];
        let n = pts.len() / 2;
        let points = Tensor::<CpuRuntime>::from_slice(&pts, &[n, 2], &device)?;
        let tri = client.delaunay(&points)?;

        verify_delaunay_mesh(&pts, &tri, n - 2)?;
        let v2s = tri.vertex_to_simplex.try_to_vec::<i64>()?;
        assert_eq!(v2s[n - 2], -1);
        assert_eq!(v2s[n - 1], -1);

        // Purely collinear input returns Err
        let col = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 1.0, 2.0, 2.0, 4.0, 3.0, 6.0],
            &[4, 2],
            &device,
        )?;
        assert!(client.delaunay(&col).is_err());

        // Non-finite input returns Err
        let nan_pts = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 1.0, 0.0, f64::NAN, 1.0],
            &[3, 2],
            &device,
        )?;
        assert!(client.delaunay(&nan_pts).is_err());
        Ok(())
    }

    #[test]
    fn test_delaunay_random_and_f32() -> Result<()> {
        let (client, device) = setup();

        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next_f64 = || -> f64 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let n = 2_000usize;
        let mut pts = Vec::with_capacity(n * 2);
        for _ in 0..n {
            pts.push(next_f64() * 100.0 - 50.0);
            pts.push(next_f64() * 100.0 - 50.0);
        }
        let points = Tensor::<CpuRuntime>::from_slice(&pts, &[n, 2], &device)?;
        let tri = client.delaunay(&points)?;
        verify_delaunay_mesh(&pts, &tri, n)?;

        // Also test F32 points & queries
        let pts_f32: Vec<f32> = pts[..400].iter().map(|&v| v as f32).collect();
        let t_f32 = Tensor::<CpuRuntime>::from_slice(&pts_f32, &[200, 2], &device)?;
        let tri_f32 = client.delaunay(&t_f32)?;
        let pts_f64_from_f32: Vec<f64> = pts_f32.iter().map(|&v| f64::from(v)).collect();
        verify_delaunay_mesh(&pts_f64_from_f32, &tri_f32, 200)?;

        let q_f32 =
            Tensor::<CpuRuntime>::from_slice(&[0.0f32, 0.0, 200.0, 200.0], &[2, 2], &device)?;
        let res_f32 = client
            .delaunay_find_simplex(&tri_f32, &q_f32)?
            .try_to_vec::<i64>()?;
        assert!(res_f32[0] >= 0);
        assert_eq!(res_f32[1], -1);

        // Empty query tensor returns [0] I64 tensor
        let empty_q = Tensor::<CpuRuntime>::zeros(&[0, 2], DType::F64, &device)?;
        let empty_res = client.delaunay_find_simplex(&tri, &empty_q)?;
        assert_eq!(empty_res.shape(), &[0]);
        assert_eq!(empty_res.dtype(), DType::I64);
        Ok(())
    }

    #[test]
    fn test_delaunay_100k_scale() -> Result<()> {
        let (client, device) = setup();

        let mut state = 0xdead_beef_cafe_babe_u64;
        let mut next_f64 = || -> f64 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        };

        let n = 100_000usize;
        let mut pts = Vec::with_capacity(n * 2);
        for _ in 0..n {
            pts.push(next_f64() * 1000.0);
            pts.push(next_f64() * 1000.0);
        }
        let points = Tensor::<CpuRuntime>::from_slice(&pts, &[n, 2], &device)?;

        let t0 = Instant::now();
        let tri = client.delaunay(&points)?;
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        verify_delaunay_mesh(&pts, &tri, n)?;

        // Query 10,000 interior + exterior points
        let m = 10_000usize;
        let mut q_pts = Vec::with_capacity(m * 2);
        for i in 0..m {
            if i % 10 == 0 {
                q_pts.push(1500.0 + next_f64() * 100.0);
                q_pts.push(1500.0 + next_f64() * 100.0);
            } else {
                q_pts.push(1.0 + next_f64() * 998.0);
                q_pts.push(1.0 + next_f64() * 998.0);
            }
        }
        let queries = Tensor::<CpuRuntime>::from_slice(&q_pts, &[m, 2], &device)?;

        let t1 = Instant::now();
        let found = client
            .delaunay_find_simplex(&tri, &queries)?
            .try_to_vec::<i64>()?;
        let query_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let simplices = tri.simplices.try_to_vec::<i64>()?;
        for (qi, &si) in found.iter().enumerate() {
            if qi % 10 == 0 {
                assert_eq!(si, -1);
            } else {
                assert!(si >= 0);
                let s = si as usize;
                let q = [q_pts[qi * 2], q_pts[qi * 2 + 1]];
                let a = simplices[s * 3] as usize;
                let b = simplices[s * 3 + 1] as usize;
                let c = simplices[s * 3 + 2] as usize;
                let pa = [pts[a * 2], pts[a * 2 + 1]];
                let pb = [pts[b * 2], pts[b * 2 + 1]];
                let pc = [pts[c * 2], pts[c * 2 + 1]];
                assert!(orient2d(pa, pb, q) >= 0.0);
                assert!(orient2d(pb, pc, q) >= 0.0);
                assert!(orient2d(pc, pa, q) >= 0.0);
            }
        }

        let csr_t0 = Instant::now();
        let (_idx, indptr) = client.delaunay_vertex_neighbors(&tri)?;
        let csr_ms = csr_t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(indptr.shape(), &[n + 1]);

        eprintln!(
            "100k Delaunay: build={build_ms:.2} ms (T={}), 10k find_simplex={query_ms:.2} ms, vertex_neighbors={csr_ms:.2} ms",
            tri.simplices.shape()[0]
        );
        Ok(())
    }
}
