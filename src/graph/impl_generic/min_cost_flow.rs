//! Minimum cost maximum flow via successive shortest path algorithm.
//!
//! Implemented sequentially at API boundary.
use crate::DType;

use super::helpers::negative_cycle;
use super::residual::Residual;
use crate::graph::traits::types::{FlowResult, GraphData, MinCostFlowOptions};
use numr::error::{Error, Result};
use numr::runtime::{Runtime, RuntimeClient};

/// Minimum cost flow via successive shortest path algorithm.
///
/// Time: O(V * E * flow_value) using Bellman-Ford for shortest paths.
/// Returns flow as a dense [n, n] matrix (flattened).
pub fn min_cost_flow_impl<R, C>(
    client: &C,
    graph: &GraphData<R>,
    source: usize,
    sink: usize,
    options: &MinCostFlowOptions,
) -> Result<FlowResult<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let n = graph.num_nodes;
    if let Some(costs) = &options.costs
        && costs.len() != n * n
    {
        return Err(Error::InvalidArgument {
            arg: "costs",
            reason: format!(
                "min_cost_flow: expected {n} x {n} costs, got {}",
                costs.len()
            ),
        });
    }
    let price = |from: usize, to: usize| options.costs.as_ref().map_or(1.0, |c| c[from * n + to]);
    let mut net = Residual::new(graph, source, sink, "min_cost_flow", price)?;
    let limit = options.max_flow.unwrap_or(f64::INFINITY);
    let mut sent = 0.0;

    while sent < limit {
        // The cheapest path with room, by Bellman-Ford: taking flow back earns
        // its cost, so costs can be negative.
        let mut cost = vec![f64::INFINITY; n];
        let mut into = vec![usize::MAX; n];
        cost[source] = 0.0;
        let mut settled = false;
        for _ in 0..=n {
            let mut updated = false;
            for (a, arc) in net.arcs.iter().enumerate() {
                let through = cost[arc.from] + arc.cost;
                if arc.capacity > net.empty && through < cost[arc.to] - 1e-12 * arc.cost.abs() {
                    cost[arc.to] = through;
                    into[arc.to] = a;
                    updated = true;
                }
            }
            if !updated {
                settled = true;
                break;
            }
        }
        if !settled {
            return Err(negative_cycle("min_cost_flow"));
        }
        if into[sink] == usize::MAX {
            break;
        }
        sent += net.push(&into, source, sink, limit - sent);
    }
    let (flow, cost) = net.flow::<R>(client.device())?;
    Ok(FlowResult {
        max_flow: sent,
        flow,
        total_cost: Some(cost),
    })
}
