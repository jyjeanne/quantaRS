//! Monte Carlo wave function (MCWF) / quantum trajectory unraveling of the
//! Lindblad master equation.
//!
//! # Mathematical description
//!
//! Each trajectory evolves a pure state under the non-Hermitian effective
//! Hamiltonian
//!
//!   H_eff = H − (i/2) Σ_k L_k† L_k
//!
//! interrupted by stochastic quantum jumps ψ → L_k ψ / ‖L_k ψ‖ that occur in a
//! time step dt with probability δp_k = dt·⟨ψ|L_k†L_k|ψ⟩. The trajectory
//! average of pure-state expectation values converges to the Lindblad result:
//! E[⟨ψ|O|ψ⟩] → Tr(ρ O).
//!
//! Trajectories are statistically independent, so they parallelize trivially:
//! [`mcwf_parallel`] distributes them over a rayon thread pool with one
//! deterministic RNG stream per trajectory (results are independent of the
//! thread schedule).
//!
//! # Complexity
//!
//! O(n_trajectories · n_steps · K · n²) — quadratic in the Hilbert-space
//! dimension n (vs. cubic for the dense master equation), which is the point
//! of the method.
//!
//! # References
//!
//! - J. Dalibard, Y. Castin, K. Mølmer, Phys. Rev. Lett. 68, 580 (1992).
//! - M. B. Plenio, P. L. Knight, Rev. Mod. Phys. 70, 101 (1998).
//!
//! # Numerical precision
//!
//! First-order jump sampling: O(dt) bias per step. Statistical error scales
//! as 1/√n_trajectories. The deterministic segments use RK4.

use ndarray::{Array1, Array2};
use quantars_core::{C64, Ket, Operator, QuantaError, Result};
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;

use crate::lindblad::{LindbladProblem, adjoint, matmul};

/// Configuration for the MCWF solver.
pub struct McwfConfig {
    /// Time step (controls both the integrator and the jump sampling bias).
    pub dt: f64,
    /// Number of time steps per trajectory.
    pub n_steps: usize,
    /// Number of stochastic trajectories to average over.
    pub n_trajectories: usize,
    /// Record observables every `record_every` steps (the initial time is
    /// always recorded). Must be ≥ 1.
    pub record_every: usize,
}

impl Default for McwfConfig {
    fn default() -> Self {
        McwfConfig {
            dt: 0.005,
            n_steps: 200,
            n_trajectories: 500,
            record_every: 10,
        }
    }
}

/// Result of an MCWF run.
pub struct McwfResult {
    /// Recording times.
    pub times: Vec<f64>,
    /// `expectations[o][t]` = trajectory average of observable `o` at time
    /// index `t`.
    pub expectations: Vec<Vec<C64>>,
}

/// Precomputed per-run data shared by all trajectories.
struct McwfKernel<'a> {
    h_eff: Array2<C64>,
    ls: Vec<Array2<C64>>,
    ldag_ls: Vec<Array2<C64>>,
    observables: &'a [Operator],
    dt: f64,
    n_steps: usize,
    record_every: usize,
    n_records: usize,
    psi0: Array1<C64>, // normalized
    n: usize,
}

impl<'a> McwfKernel<'a> {
    fn new(
        problem: &LindbladProblem,
        psi0: &Ket,
        observables: &'a [Operator],
        config: &McwfConfig,
    ) -> Result<Self> {
        let n = psi0.dim();
        if problem.hamiltonian.dim() != n {
            return Err(QuantaError::DimensionMismatch {
                expected: n,
                got: problem.hamiltonian.dim(),
            });
        }
        if config.record_every == 0 {
            return Err(QuantaError::InvalidState(
                "mcwf: record_every must be ≥ 1".into(),
            ));
        }
        if config.n_trajectories == 0 {
            return Err(QuantaError::InvalidState(
                "mcwf: need at least one trajectory".into(),
            ));
        }

        let ls: Vec<Array2<C64>> = problem
            .collapse_ops
            .iter()
            .map(|l| l.data().clone())
            .collect();
        let ldag_ls: Vec<Array2<C64>> = ls.iter().map(|l| matmul(&adjoint(l), l)).collect();

        // H_eff = H − (i/2) Σ L†L.
        let mut h_eff = problem.hamiltonian.data().clone();
        let minus_half_i = C64::new(0.0, -0.5);
        for ll in &ldag_ls {
            h_eff.zip_mut_with(ll, |h, &v| *h += minus_half_i * v);
        }

        let mut psi = psi0.data().clone();
        let nrm = psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if nrm == 0.0 {
            return Err(QuantaError::InvalidState("mcwf: zero initial state".into()));
        }
        psi.mapv_inplace(|z| z / nrm);

        Ok(McwfKernel {
            h_eff,
            ls,
            ldag_ls,
            observables,
            dt: config.dt,
            n_steps: config.n_steps,
            record_every: config.record_every,
            n_records: 1 + config.n_steps / config.record_every,
            psi0: psi,
            n,
        })
    }

    fn apply_mat(&self, m: &Array2<C64>, psi: &Array1<C64>) -> Array1<C64> {
        let n = self.n;
        let mut out = Array1::<C64>::zeros(n);
        for r in 0..n {
            for c in 0..n {
                out[r] += m[(r, c)] * psi[c];
            }
        }
        out
    }

    /// dψ/dt = −i H_eff ψ
    fn deriv(&self, psi: &Array1<C64>) -> Array1<C64> {
        let n = self.n;
        let minus_i = C64::new(0.0, -1.0);
        let mut out = Array1::<C64>::zeros(n);
        for r in 0..n {
            let mut acc = C64::new(0.0, 0.0);
            for c in 0..n {
                acc += self.h_eff[(r, c)] * psi[c];
            }
            out[r] = minus_i * acc;
        }
        out
    }

    fn record(&self, psi: &Array1<C64>, sums: &mut [Vec<C64>], idx: usize) {
        for (o, obs) in self.observables.iter().enumerate() {
            let od = obs.data();
            let mut acc = C64::new(0.0, 0.0);
            for r in 0..self.n {
                let mut row = C64::new(0.0, 0.0);
                for c in 0..self.n {
                    row += od[(r, c)] * psi[c];
                }
                acc += psi[r].conj() * row;
            }
            sums[o][idx] += acc;
        }
    }

    /// Run one trajectory; returns its observable contributions
    /// (`[n_observables][n_records]`).
    fn run_trajectory(&self, rng: &mut impl Rng) -> Vec<Vec<C64>> {
        let mut sums: Vec<Vec<C64>> =
            vec![vec![C64::new(0.0, 0.0); self.n_records]; self.observables.len()];
        let mut psi = self.psi0.clone();
        let dt = self.dt;

        let mut record_idx = 0usize;
        self.record(&psi, &mut sums, record_idx);
        record_idx += 1;

        for step in 0..self.n_steps {
            // Jump probabilities δp_k = dt·⟨ψ|L†L|ψ⟩.
            let dps: Vec<f64> = self
                .ldag_ls
                .iter()
                .map(|ll| {
                    let llpsi = self.apply_mat(ll, &psi);
                    let e: C64 = psi
                        .iter()
                        .zip(llpsi.iter())
                        .map(|(a, b)| a.conj() * b)
                        .sum();
                    dt * e.re
                })
                .collect();
            let dp: f64 = dps.iter().sum();

            let r: f64 = rng.random();
            if r < dp {
                // Quantum jump: choose channel k with probability δp_k/δp.
                let mut target = r / dp;
                let mut chosen = self.ls.len() - 1;
                for (k, &dpk) in dps.iter().enumerate() {
                    let w = dpk / dp;
                    if target < w {
                        chosen = k;
                        break;
                    }
                    target -= w;
                }
                psi = self.apply_mat(&self.ls[chosen], &psi);
            } else {
                // Deterministic non-Hermitian segment (RK4).
                let k1 = self.deriv(&psi);
                let k2 = self.deriv(&add_scaled_vec(&psi, &k1, 0.5 * dt));
                let k3 = self.deriv(&add_scaled_vec(&psi, &k2, 0.5 * dt));
                let k4 = self.deriv(&add_scaled_vec(&psi, &k3, dt));
                let sixth = C64::new(dt / 6.0, 0.0);
                for i in 0..self.n {
                    psi[i] += sixth
                        * (k1[i] + C64::new(2.0, 0.0) * k2[i] + C64::new(2.0, 0.0) * k3[i] + k4[i]);
                }
            }

            // Renormalize after either branch.
            let nrm = psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            if nrm > 0.0 {
                psi.mapv_inplace(|z| z / nrm);
            }

            if (step + 1) % self.record_every == 0 {
                self.record(&psi, &mut sums, record_idx);
                record_idx += 1;
            }
        }
        sums
    }

    fn times(&self) -> Vec<f64> {
        (0..self.n_records)
            .map(|k| (k * self.record_every) as f64 * self.dt)
            .collect()
    }

    fn average(&self, total: Vec<Vec<C64>>, n_trajectories: usize) -> McwfResult {
        let inv = C64::new(1.0 / n_trajectories as f64, 0.0);
        McwfResult {
            times: self.times(),
            expectations: total
                .into_iter()
                .map(|row| row.into_iter().map(|v| v * inv).collect())
                .collect(),
        }
    }
}

fn sum_contributions(mut acc: Vec<Vec<C64>>, item: Vec<Vec<C64>>) -> Vec<Vec<C64>> {
    for (a_row, i_row) in acc.iter_mut().zip(item.into_iter()) {
        for (a, i) in a_row.iter_mut().zip(i_row.into_iter()) {
            *a += i;
        }
    }
    acc
}

/// Run the MCWF quantum-trajectory algorithm serially with a caller-supplied
/// RNG and average the given observables over trajectories.
///
/// # Example
/// ```ignore
/// let result = mcwf(&problem, &psi0, &[number_op], &McwfConfig::default(), &mut rng)?;
/// ```
pub fn mcwf(
    problem: &LindbladProblem,
    psi0: &Ket,
    observables: &[Operator],
    config: &McwfConfig,
    rng: &mut impl Rng,
) -> Result<McwfResult> {
    let kernel = McwfKernel::new(problem, psi0, observables, config)?;

    let mut total: Vec<Vec<C64>> =
        vec![vec![C64::new(0.0, 0.0); kernel.n_records]; observables.len()];
    for _ in 0..config.n_trajectories {
        total = sum_contributions(total, kernel.run_trajectory(rng));
    }
    Ok(kernel.average(total, config.n_trajectories))
}

/// Parallel MCWF: trajectories are distributed over the rayon thread pool.
///
/// Each trajectory uses its own RNG seeded as `base_seed + trajectory_index`,
/// so the result is fully deterministic and independent of thread scheduling
/// — `mcwf_parallel(.., seed)` always returns the same averages.
///
/// # Complexity
///
/// Same total work as [`mcwf`]; wall-clock divides by the number of cores
/// (trajectories are embarrassingly parallel).
pub fn mcwf_parallel(
    problem: &LindbladProblem,
    psi0: &Ket,
    observables: &[Operator],
    config: &McwfConfig,
    base_seed: u64,
) -> Result<McwfResult> {
    let kernel = McwfKernel::new(problem, psi0, observables, config)?;

    let zero = || vec![vec![C64::new(0.0, 0.0); kernel.n_records]; observables.len()];
    let total = (0..config.n_trajectories)
        .into_par_iter()
        .map(|traj| {
            let mut rng = StdRng::seed_from_u64(base_seed.wrapping_add(traj as u64));
            kernel.run_trajectory(&mut rng)
        })
        .fold(zero, sum_contributions)
        .reduce(zero, sum_contributions);

    Ok(kernel.average(total, config.n_trajectories))
}

fn add_scaled_vec(a: &Array1<C64>, b: &Array1<C64>, s: f64) -> Array1<C64> {
    let mut out = a.clone();
    let sc = C64::new(s, 0.0);
    out.zip_mut_with(b, |o, &bi| *o += sc * bi);
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lindblad::{LindbladConfig, lindblad_evolve};
    use quantars_core::{
        DensityMatrix,
        operators::{pauli_minus, pauli_x, pauli_z},
    };

    /// Excited-state decay: trajectory average of P_e(t=1) must match
    /// e^{−γ} within Monte Carlo error.
    #[test]
    fn test_mcwf_decay_matches_analytic() {
        let gamma: f64 = 0.5;
        let problem = LindbladProblem {
            hamiltonian: Operator::zeros(2),
            collapse_ops: vec![pauli_minus() * gamma.sqrt()],
        };
        // Projector onto the excited state |0⟩.
        let p_e = Operator::from_fn(2, |r, c| {
            if r == 0 && c == 0 {
                C64::new(1.0, 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });

        let psi0 = Ket::basis(2, 0);
        let config = McwfConfig {
            dt: 0.002,
            n_steps: 500, // T = 1
            n_trajectories: 1000,
            record_every: 500,
        };
        let mut rng = StdRng::seed_from_u64(42);
        let result = mcwf(&problem, &psi0, &[p_e], &config, &mut rng).unwrap();

        let p_final = result.expectations[0].last().unwrap().re;
        let analytic = (-gamma * 1.0f64).exp();
        // 1000 trajectories → σ ≈ 0.015; allow 4σ.
        assert!(
            (p_final - analytic).abs() < 0.06,
            "MCWF P_e(1) = {}, analytic = {}",
            p_final,
            analytic
        );
    }

    /// Driven damped qubit: MCWF average must agree with the dense Lindblad
    /// solution within Monte Carlo error.
    #[test]
    fn test_mcwf_agrees_with_lindblad() {
        let problem = LindbladProblem {
            hamiltonian: pauli_x() * 1.0,
            collapse_ops: vec![pauli_minus() * 0.4f64.sqrt()],
        };
        let t_final = 1.0;

        // Dense reference.
        let rho0 = DensityMatrix::from_pure(&Ket::basis(2, 0));
        let dense = lindblad_evolve(
            &problem,
            &rho0,
            &LindbladConfig {
                dt: 1e-3,
                n_steps: 1000,
                store_every: 0,
            },
        )
        .unwrap();
        let z_dense = dense.final_state.expectation(&pauli_z()).unwrap().re;

        // Trajectories.
        let config = McwfConfig {
            dt: 0.002,
            n_steps: 500,
            n_trajectories: 1500,
            record_every: 500,
        };
        let mut rng = StdRng::seed_from_u64(7);
        let result = mcwf(&problem, &Ket::basis(2, 0), &[pauli_z()], &config, &mut rng).unwrap();
        let z_mcwf = result.expectations[0].last().unwrap().re;

        assert!(
            (z_mcwf - z_dense).abs() < 0.08,
            "MCWF ⟨Z⟩ = {} vs Lindblad ⟨Z⟩ = {} at t = {}",
            z_mcwf,
            z_dense,
            t_final
        );
    }

    /// Parallel MCWF: deterministic for a fixed seed and consistent with the
    /// analytic decay law.
    #[test]
    fn test_mcwf_parallel_deterministic_and_correct() {
        let gamma: f64 = 0.5;
        let problem = LindbladProblem {
            hamiltonian: Operator::zeros(2),
            collapse_ops: vec![pauli_minus() * gamma.sqrt()],
        };
        let p_e = Operator::from_fn(2, |r, c| {
            if r == 0 && c == 0 {
                C64::new(1.0, 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });
        let psi0 = Ket::basis(2, 0);
        let config = McwfConfig {
            dt: 0.002,
            n_steps: 500,
            n_trajectories: 1000,
            record_every: 500,
        };

        let r1 = mcwf_parallel(&problem, &psi0, std::slice::from_ref(&p_e), &config, 123).unwrap();
        let r2 = mcwf_parallel(&problem, &psi0, std::slice::from_ref(&p_e), &config, 123).unwrap();

        // Determinism: identical bit-for-bit despite thread scheduling.
        for (a, b) in r1.expectations[0].iter().zip(r2.expectations[0].iter()) {
            assert_eq!(a, b, "parallel MCWF must be deterministic per seed");
        }

        let p_final = r1.expectations[0].last().unwrap().re;
        let analytic = (-gamma * 1.0f64).exp();
        assert!(
            (p_final - analytic).abs() < 0.06,
            "parallel MCWF P_e(1) = {}, analytic = {}",
            p_final,
            analytic
        );
    }
}
