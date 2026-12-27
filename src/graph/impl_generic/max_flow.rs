//! Maximum flow via Edmonds-Karp (BFS-based Ford-Fulkerson).
//!
//! Implemented sequentially at API boundary.
use crate::DType;

use std::collections::VecDeque;

use super::residual::Residual;
use crate::graph::traits::types::{FlowResult, GraphData};
use numr::error::Result;
use numr::runtime::{Runtime, RuntimeClient};

/// Maximum flow via Edmonds-Karp (BFS-based Ford-Fulkerson).
///
/// Time: O(V * E^2).
/// Returns flow as a dense [n, n] matrix (flattened).
pub fn max_flow_impl<R, C>(
    client: &C,
    graph: &GraphData<R>,
    source: usize,
    sink: usize,
) -> Result<FlowResult<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let mut net = Residual::new(graph, source, sink, "max_flow", |_, _| 0.0)?;
    let mut max_flow = 0.0;
    loop {
        // The path with the fewest edges that still has room.
        let mut into = vec![usize::MAX; graph.num_nodes];
        let mut queue = VecDeque::from([source]);
        while let Some(u) = queue.pop_front() {
            for &a in &net.leaving[u] {
                let v = net.arcs[a].to;
                if v != source && into[v] == usize::MAX && net.arcs[a].capacity > net.empty {
                    into[v] = a;
                    queue.push_back(v);
                }
            }
        }
        if into[sink] == usize::MAX {
            break;
        }
        max_flow += net.push(&into, source, sink, f64::INFINITY);
    }
    let (flow, _) = net.flow::<R>(client.device())?;
    Ok(FlowResult {
        max_flow,
        flow,
        total_cost: None,
    })
}
