//! Residual network shared by the flow algorithms.
use crate::DType;

use super::helpers::{extract_csr_arrays, validate_node};
use crate::graph::traits::types::GraphData;
use numr::error::{Error, Result};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// One direction of an edge. Its opposite is at the index with the last bit flipped.
pub struct Arc {
    pub from: usize,
    pub to: usize,
    pub capacity: f64,
    pub cost: f64,
}

/// What each edge can still carry, and what can still be taken back.
pub struct Residual {
    pub arcs: Vec<Arc>,
    pub leaving: Vec<Vec<usize>>,
    /// Capacities up to this are rounding left over from earlier paths.
    pub empty: f64,
}

impl Residual {
    /// Read the capacities of `graph`; `cost(from, to)` prices each edge.
    pub fn new<R: Runtime<DType = DType>>(
        graph: &GraphData<R>,
        source: usize,
        sink: usize,
        name: &'static str,
        cost: impl Fn(usize, usize) -> f64,
    ) -> Result<Self> {
        validate_node(source, graph.num_nodes, name)?;
        validate_node(sink, graph.num_nodes, name)?;
        if source == sink {
            return Err(Error::InvalidArgument {
                arg: "sink",
                reason: format!("{name}: source and sink are the same node"),
            });
        }
        let (rows, columns, capacities, n) = extract_csr_arrays(graph)?;
        let (mut arcs, mut leaving, mut largest) = (vec![], vec![vec![]; n], 0.0f64);
        for from in 0..n {
            for i in rows[from] as usize..rows[from + 1] as usize {
                let (to, capacity) = (columns[i] as usize, capacities[i]);
                if !(capacity >= 0.0 && capacity.is_finite()) {
                    return Err(Error::InvalidArgument {
                        arg: "graph",
                        reason: format!(
                            "{name}: capacities must be finite and zero or more, found {capacity}"
                        ),
                    });
                }
                if from == to {
                    continue;
                }
                largest = largest.max(capacity);
                let cost = cost(from, to);
                leaving[from].push(arcs.len());
                arcs.push(Arc {
                    from,
                    to,
                    capacity,
                    cost,
                });
                leaving[to].push(arcs.len());
                arcs.push(Arc {
                    from: to,
                    to: from,
                    capacity: 0.0,
                    cost: -cost,
                });
            }
        }
        Ok(Self {
            arcs,
            leaving,
            empty: largest * 1e-13,
        })
    }

    /// Send as much as the path into `sink` allows, at most `limit`.
    ///
    /// `into[v]` is the arc that reaches `v`.
    pub fn push(&mut self, into: &[usize], source: usize, sink: usize, limit: f64) -> f64 {
        let mut path = vec![];
        let mut at = sink;
        while at != source {
            path.push(into[at]);
            at = self.arcs[into[at]].from;
        }
        let sent = path
            .iter()
            .fold(limit, |least, &a| least.min(self.arcs[a].capacity));
        for a in path {
            self.arcs[a].capacity -= sent;
            self.arcs[a ^ 1].capacity += sent;
        }
        sent
    }

    /// The flow from each node to each other, flattened, and its total cost.
    pub fn flow<R: Runtime<DType = DType>>(&self, device: &R::Device) -> Result<(Tensor<R>, f64)> {
        let n = self.leaving.len();
        let mut flow = vec![0.0; n * n];
        let mut cost = 0.0;
        for pair in self.arcs.as_chunks::<2>().0 {
            // What can be taken back is what was sent.
            flow[pair[0].from * n + pair[0].to] += pair[1].capacity;
            cost += pair[1].capacity * pair[0].cost;
        }
        Ok((Tensor::from_slice(&flow, &[n * n], device)?, cost))
    }
}
