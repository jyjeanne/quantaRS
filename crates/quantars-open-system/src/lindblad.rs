//! Lindblad master equation solver (dense, fixed-step RK4).
//!
//! # Mathematical description
//!
//! Integrates the GKSL (Lindblad) master equation
//!
//!   dρ/dt = −i[H, ρ] + Σ_k ( L_k ρ L_k† − ½ {L_k† L_k, ρ} )
//!
//! with a classical 4th-order Runge-Kutta scheme on the dense density matrix.
//!
//! # Complexity
//!
//! O(n_steps · K · n³) for Hilbert-space dimension n and K collapse operators
//! (each RK4 stage costs a handful of n×n matrix multiplications).
//!
//! # References
//!
//! - G. Lindblad, Commun. Math. Phys. 48, 119 (1976).
//! - H.-P. Breuer, F. Petruccione, *The Theory of Open Quantum Systems* (2002).
//!
//! # Numerical precision
//!
//! Global error is O(dt⁴). The evolution is trace-preserving up to integrator
//! error; Hermiticity is preserved exactly by the RHS structure.

use ndarray::Array2;
use quantars_core::{C64, DensityMatrix, Operator, QuantaError, Result};

/// An open quantum system: Hamiltonian plus collapse (jump) operators.
///
/// Rates are absorbed into the operators: for a decay rate γ pass `√γ · L`.
pub struct LindbladProblem {
    pub hamiltonian: Operator,
    pub collapse_ops: Vec<Operator>,
}

/// Configuration for `lindblad_evolve`.
pub struct LindbladConfig {
    /// Integrator time step.
    pub dt: f64,
    /// Number of RK4 steps.
    pub n_steps: usize,
    /// Store the state every `store_every` steps (0 = store only the final
    /// state). The initial state is always stored when `store_every > 0`.
    pub store_every: usize,
}

impl Default for LindbladConfig {
    fn default() -> Self {
        LindbladConfig {
            dt: 0.01,
            n_steps: 100,
            store_every: 0,
        }
    }
}

/// Result of a Lindblad evolution.
pub struct LindbladResult {
    /// Times of the stored states.
    pub times: Vec<f64>,
    /// Stored snapshots (per `store_every`).
    pub states: Vec<DensityMatrix>,
    /// State after the full evolution.
    pub final_state: DensityMatrix,
}

/// Integrate the Lindblad master equation.
///
/// # Example
/// ```ignore
/// // Damped two-level atom: dρ/dt = γ D[σ−]ρ.
/// let problem = LindbladProblem {
///     hamiltonian: Operator::zeros(2),
///     collapse_ops: vec![pauli_minus() * gamma.sqrt()],
/// };
/// let result = lindblad_evolve(&problem, &rho0, &LindbladConfig::default())?;
/// ```
pub fn lindblad_evolve(
    problem: &LindbladProblem,
    rho0: &DensityMatrix,
    config: &LindbladConfig,
) -> Result<LindbladResult> {
    let n = rho0.dim();
    if problem.hamiltonian.dim() != n {
        return Err(QuantaError::DimensionMismatch {
            expected: n,
            got: problem.hamiltonian.dim(),
        });
    }
    for (k, l) in problem.collapse_ops.iter().enumerate() {
        if l.dim() != n {
            return Err(QuantaError::DimensionMessage(format!(
                "collapse operator {} has dimension {}, expected {}",
                k,
                l.dim(),
                n
            )));
        }
    }
    if config.dt <= 0.0 {
        return Err(QuantaError::InvalidState(
            "lindblad_evolve: dt must be positive".into(),
        ));
    }

    let h = problem.hamiltonian.data().clone();
    // Precompute L_k, L_k†, and L_k†L_k.
    let ls: Vec<Array2<C64>> = problem
        .collapse_ops
        .iter()
        .map(|l| l.data().clone())
        .collect();
    let ldags: Vec<Array2<C64>> = ls.iter().map(adjoint).collect();
    let ldag_ls: Vec<Array2<C64>> = ls
        .iter()
        .zip(ldags.iter())
        .map(|(l, ld)| matmul(ld, l))
        .collect();

    let rhs = |rho: &Array2<C64>| -> Array2<C64> {
        // −i[H, ρ]
        let h_rho = matmul(&h, rho);
        let rho_h = matmul(rho, &h);
        let mut out = Array2::<C64>::zeros((n, n));
        let minus_i = C64::new(0.0, -1.0);
        for r in 0..n {
            for c in 0..n {
                out[(r, c)] = minus_i * (h_rho[(r, c)] - rho_h[(r, c)]);
            }
        }
        // Σ_k ( L ρ L† − ½ {L†L, ρ} )
        for (k, l) in ls.iter().enumerate() {
            let l_rho = matmul(l, rho);
            let l_rho_ldag = matmul(&l_rho, &ldags[k]);
            let ll_rho = matmul(&ldag_ls[k], rho);
            let rho_ll = matmul(rho, &ldag_ls[k]);
            let half = C64::new(0.5, 0.0);
            for r in 0..n {
                for c in 0..n {
                    out[(r, c)] += l_rho_ldag[(r, c)] - half * (ll_rho[(r, c)] + rho_ll[(r, c)]);
                }
            }
        }
        out
    };

    let mut rho = rho0.data().clone();
    let mut times = Vec::new();
    let mut states = Vec::new();
    if config.store_every > 0 {
        times.push(0.0);
        states.push(DensityMatrix::unchecked(rho.clone()));
    }

    let dt = config.dt;
    for step in 0..config.n_steps {
        // Classical RK4.
        let k1 = rhs(&rho);
        let k2 = rhs(&add_scaled(&rho, &k1, 0.5 * dt));
        let k3 = rhs(&add_scaled(&rho, &k2, 0.5 * dt));
        let k4 = rhs(&add_scaled(&rho, &k3, dt));

        let sixth = dt / 6.0;
        for r in 0..n {
            for c in 0..n {
                rho[(r, c)] += sixth
                    * (k1[(r, c)]
                        + C64::new(2.0, 0.0) * k2[(r, c)]
                        + C64::new(2.0, 0.0) * k3[(r, c)]
                        + k4[(r, c)]);
            }
        }

        if config.store_every > 0 && (step + 1) % config.store_every == 0 {
            times.push(dt * (step + 1) as f64);
            states.push(DensityMatrix::unchecked(rho.clone()));
        }
    }

    Ok(LindbladResult {
        times,
        states,
        final_state: DensityMatrix::unchecked(rho),
    })
}

// ---------------------------------------------------------------------------
// Local dense helpers
// ---------------------------------------------------------------------------

pub(crate) fn matmul(a: &Array2<C64>, b: &Array2<C64>) -> Array2<C64> {
    let (m, k) = a.dim();
    let n = b.ncols();
    let mut out = Array2::<C64>::zeros((m, n));
    for i in 0..m {
        for l in 0..k {
            let ail = a[(i, l)];
            if ail == C64::new(0.0, 0.0) {
                continue;
            }
            for j in 0..n {
                out[(i, j)] += ail * b[(l, j)];
            }
        }
    }
    out
}

pub(crate) fn adjoint(m: &Array2<C64>) -> Array2<C64> {
    let (rows, cols) = m.dim();
    let mut out = Array2::<C64>::zeros((cols, rows));
    for r in 0..rows {
        for c in 0..cols {
            out[(c, r)] = m[(r, c)].conj();
        }
    }
    out
}

fn add_scaled(a: &Array2<C64>, b: &Array2<C64>, s: f64) -> Array2<C64> {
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
    use quantars_core::{Ket, operators::pauli_minus, operators::pauli_x};

    /// Damped two-level atom with no Hamiltonian: excited-state population
    /// decays as e^{−γt}. (quantars convention: |0⟩ is "up"/excited for
    /// σ− = |1⟩⟨0|.)
    #[test]
    fn test_decay_matches_analytic() {
        let gamma: f64 = 0.5;
        let problem = LindbladProblem {
            hamiltonian: Operator::zeros(2),
            collapse_ops: vec![pauli_minus() * gamma.sqrt()],
        };
        let rho0 = DensityMatrix::from_pure(&Ket::basis(2, 0));

        let t_final = 1.0;
        let config = LindbladConfig {
            dt: 1e-3,
            n_steps: 1000,
            store_every: 0,
        };
        let result = lindblad_evolve(&problem, &rho0, &config).unwrap();

        let p_e = result.final_state.data()[(0, 0)].re;
        let expected = (-gamma * t_final).exp();
        assert!(
            (p_e - expected).abs() < 1e-8,
            "P_e(1) = {}, analytic = {}",
            p_e,
            expected
        );

        // Trace must remain 1.
        let trace = result.final_state.trace();
        assert!((trace.re - 1.0).abs() < 1e-10 && trace.im.abs() < 1e-12);
    }

    /// Driven + damped qubit: trace and Hermiticity are preserved.
    #[test]
    fn test_driven_damped_trace_preserved() {
        let problem = LindbladProblem {
            hamiltonian: pauli_x() * 1.0,
            collapse_ops: vec![pauli_minus() * 0.3f64.sqrt()],
        };
        let rho0 = DensityMatrix::from_pure(&Ket::basis(2, 1));
        let config = LindbladConfig {
            dt: 1e-3,
            n_steps: 2000,
            store_every: 500,
        };
        let result = lindblad_evolve(&problem, &rho0, &config).unwrap();

        assert_eq!(result.states.len(), 5); // t = 0.0, 0.5, 1.0, 1.5, 2.0
        for state in &result.states {
            let tr = state.trace();
            assert!((tr.re - 1.0).abs() < 1e-9, "trace drifted: {}", tr.re);
            let d = state.data();
            for r in 0..2 {
                for c in 0..2 {
                    assert!((d[(r, c)] - d[(c, r)].conj()).norm() < 1e-10);
                }
            }
        }
    }
}
