//! # quantars-distributed
//!
//! Large-scale execution layer for QuantaRS.
//!
//! ## Status (prototype)
//!
//! Two execution layers share the same collective shape (`scatter_map` ↔
//! MPI scatter + gather, `map_reduce` ↔ scatter + reduce):
//!
//! - [`LocalCluster`] — shared-memory work scheduler built on rayon.
//! - [`tcp::RemoteCluster`] / [`tcp::WorkerServer`] — multi-process /
//!   multi-node execution over TCP with a length-prefixed JSON protocol.
//!
//! MPI and gRPC transports (v1.0) will slot in behind the same API.
//!
//! Typical workloads:
//! - Monte Carlo trajectory sampling (see also
//!   `quantars_open_system::mcwf_parallel`)
//! - Parameter sweeps (phase diagrams: one DMRG run per task index)
//! - Independent observable evaluation
//!
//! ## Determinism
//!
//! Both collectives return results indexed by task id, independent of the
//! thread schedule; with per-task seeded RNGs whole runs are reproducible.

pub mod tcp;

use rayon::prelude::*;

pub use quantars_core::{QuantaError, Result};
pub use tcp::{RemoteCluster, WorkerServer};

/// Shared-memory execution pool with MPI-shaped collective operations.
pub struct LocalCluster {
    pool: rayon::ThreadPool,
}

impl LocalCluster {
    /// Create a cluster over `n_threads` workers (`None` = one per core).
    pub fn new(n_threads: Option<usize>) -> Result<Self> {
        let mut builder = rayon::ThreadPoolBuilder::new();
        if let Some(n) = n_threads {
            if n == 0 {
                return Err(QuantaError::InvalidState(
                    "LocalCluster: need at least one worker".into(),
                ));
            }
            builder = builder.num_threads(n);
        }
        let pool = builder
            .build()
            .map_err(|e| QuantaError::InvalidState(format!("thread pool creation failed: {e}")))?;
        Ok(LocalCluster { pool })
    }

    /// Number of worker threads.
    pub fn n_workers(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Scatter task indices `0..n_tasks` over the workers and gather the
    /// results in task order (MPI scatter + gather).
    ///
    /// # Example
    /// ```ignore
    /// // Phase diagram: one DMRG run per transverse field value.
    /// let energies = cluster.scatter_map(n_points, |i| {
    ///     let h = 0.1 * i as f64;
    ///     dmrg(&Ising1D::new(32, 1.0, h).to_mpo(), &config).unwrap().energy
    /// });
    /// ```
    pub fn scatter_map<T, F>(&self, n_tasks: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync + Send,
    {
        self.pool
            .install(|| (0..n_tasks).into_par_iter().map(f).collect())
    }

    /// Scatter task indices over the workers and combine the results with a
    /// binary reduction (MPI scatter + reduce). Returns `None` when
    /// `n_tasks == 0`.
    ///
    /// `reduce` must be associative for the result to be deterministic.
    pub fn map_reduce<T, F, R>(&self, n_tasks: usize, map: F, reduce: R) -> Option<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync + Send,
        R: Fn(T, T) -> T + Sync + Send,
    {
        self.pool
            .install(|| (0..n_tasks).into_par_iter().map(map).reduce_with(reduce))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scatter_map_preserves_task_order() {
        let cluster = LocalCluster::new(Some(4)).unwrap();
        let out = cluster.scatter_map(100, |i| i * i);
        let expected: Vec<usize> = (0..100).map(|i| i * i).collect();
        assert_eq!(out, expected);
    }

    #[test]
    fn test_map_reduce_sum() {
        let cluster = LocalCluster::new(None).unwrap();
        let total = cluster
            .map_reduce(1000, |i| i as u64, |a, b| a + b)
            .unwrap();
        assert_eq!(total, 999 * 1000 / 2);
        assert!(cluster.n_workers() >= 1);
    }

    #[test]
    fn test_map_reduce_empty() {
        let cluster = LocalCluster::new(Some(2)).unwrap();
        let none = cluster.map_reduce(0, |i| i, |a, b| a + b);
        assert!(none.is_none());
    }

    /// Deterministic Monte Carlo with per-task RNG streams: the same seeds
    /// give the same estimate regardless of worker count.
    #[test]
    fn test_monte_carlo_deterministic_across_worker_counts() {
        let estimate = |workers: usize| -> f64 {
            let cluster = LocalCluster::new(Some(workers)).unwrap();
            let n_tasks = 64;
            let samples_per_task = 1000;
            let hits = cluster
                .map_reduce(
                    n_tasks,
                    |task| {
                        // xorshift stream seeded by task id.
                        let mut state: u64 = 0x9e3779b97f4a7c15 ^ (task as u64 + 1);
                        let mut next = || -> f64 {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            (state >> 11) as f64 / (1u64 << 53) as f64
                        };
                        let mut hits = 0u64;
                        for _ in 0..samples_per_task {
                            let (x, y) = (next(), next());
                            if x * x + y * y <= 1.0 {
                                hits += 1;
                            }
                        }
                        hits
                    },
                    |a, b| a + b,
                )
                .unwrap();
            4.0 * hits as f64 / (n_tasks * samples_per_task) as f64
        };

        let pi_2 = estimate(2);
        let pi_8 = estimate(8);
        assert_eq!(pi_2, pi_8, "result must not depend on worker count");
        assert!((pi_2 - std::f64::consts::PI).abs() < 0.05, "π ≈ {}", pi_2);
    }
}
