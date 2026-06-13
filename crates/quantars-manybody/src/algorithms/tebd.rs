//! TEBD (Time-Evolving Block Decimation) for MPS time evolution.
//!
//! # Mathematical description
//!
//! Evolves an MPS under a nearest-neighbor Hamiltonian H = Σ_i h_{i,i+1}
//! using a first-order Trotter decomposition:
//!
//!   U(δt) ≈ Π_{i even} e^{−i δt h_{i,i+1}} · Π_{i odd} e^{−i δt h_{i,i+1}}
//!
//! Imaginary-time mode replaces e^{−i δt h} with e^{−δt h}, which projects
//! onto the ground state for δt·n_steps → ∞ (with re-normalization).
//!
//! # Complexity
//!
//! O(N · χ³ · d³) per Trotter step.
//!
//! # References
//!
//! - G. Vidal, Phys. Rev. Lett. 91, 147902 (2003).
//! - U. Schollwöck, Annals of Physics 326, 96 (2011), §7.
//!
//! # Numerical precision
//!
//! First-order Trotter error is O(δt²) per step, O(δt · T) accumulated.
//! Truncation adds an error controlled by `chi_max` and `tol`.

use ndarray::{Array2, Array3, Array4};
use quantars_core::operators::{identity, kron, pauli_minus, pauli_plus, pauli_x, pauli_z};
use quantars_core::{Operator, QuantaError, Result};
use quantars_linalg::truncated_svd;
use quantars_tensor::Mps;

use crate::C64;

/// Configuration for TEBD evolution.
pub struct TebdConfig {
    /// Trotter time step (must match the `dt` the gates were built with).
    pub dt: f64,
    /// Number of Trotter steps.
    pub n_steps: usize,
    /// Maximum MPS bond dimension.
    pub chi_max: usize,
    /// Relative singular-value cutoff: values below `tol * s_max` are dropped.
    pub tol: f64,
    /// If true, evolve with e^{−τH} (ground-state projection) and re-normalize.
    pub imaginary_time: bool,
}

impl Default for TebdConfig {
    fn default() -> Self {
        TebdConfig {
            dt: 0.01,
            n_steps: 100,
            chi_max: 32,
            tol: 1e-10,
            imaginary_time: false,
        }
    }
}

/// Result of a TEBD run.
pub struct TebdResult {
    /// Evolved MPS.
    pub state: Mps,
    /// Total evolved time (dt · n_steps).
    pub time: f64,
}

/// Pre-exponentiated two-site gates, one per bond.
///
/// Gate convention: `gates[i]` has shape [d, d, d, d] indexed as
/// [s1_out, s2_out, s1_in, s2_in], acting on the bond (i, i+1).
pub struct TebdGates {
    pub gates: Vec<Array4<C64>>,
    pub n_sites: usize,
    pub phys_dim: usize,
}

impl TebdGates {
    /// Build gates for the transverse-field Ising model.
    ///
    /// Bond Hamiltonian: h_{i,i+1} = −J Z⊗Z − h(f_i X⊗I + f_{i+1} I⊗X),
    /// where f_k = 1 for boundary sites (covered by a single bond) and 1/2
    /// for interior sites (shared between two bonds).
    pub fn from_ising(model: &crate::models::Ising1D, dt: f64, imaginary: bool) -> Self {
        let n = model.n_sites;
        let d = 2usize;
        let z = pauli_z();
        let x = pauli_x();
        let id = identity(2);

        let gates = (0..n - 1)
            .map(|i| {
                let fl = if i == 0 { 1.0 } else { 0.5 };
                let fr = if i + 1 == n - 1 { 1.0 } else { 0.5 };

                let mut h_bond = kron(&z, &z) * (-model.j);
                h_bond = h_bond
                    .add_scaled(&kron(&x, &id), C64::new(-model.h * fl, 0.0))
                    .expect("from_ising: X⊗I term");
                h_bond = h_bond
                    .add_scaled(&kron(&id, &x), C64::new(-model.h * fr, 0.0))
                    .expect("from_ising: I⊗X term");

                compute_gate(&h_bond, d, dt, imaginary)
            })
            .collect();

        TebdGates {
            gates,
            n_sites: n,
            phys_dim: d,
        }
    }

    /// Build gates for the XXZ Heisenberg model.
    ///
    /// Bond Hamiltonian:
    /// h_{i,i+1} = Jxy/2 (S⁺⊗S⁻ + S⁻⊗S⁺) + Jz Sz⊗Sz − h(f_i Sz⊗I + f_{i+1} I⊗Sz),
    /// with Sz = Z/2 and boundary weights f_k as in `from_ising`.
    pub fn from_heisenberg(model: &crate::models::HeisenbergXXZ, dt: f64, imaginary: bool) -> Self {
        let n = model.n_sites;
        let d = 2usize;
        let sp = pauli_plus();
        let sm = pauli_minus();
        let sz = pauli_z() * 0.5;
        let id = identity(2);

        let gates = (0..n - 1)
            .map(|i| {
                let fl = if i == 0 { 1.0 } else { 0.5 };
                let fr = if i + 1 == n - 1 { 1.0 } else { 0.5 };

                let mut h_bond = kron(&sp, &sm) * (model.jxy / 2.0);
                h_bond = h_bond
                    .add_scaled(&kron(&sm, &sp), C64::new(model.jxy / 2.0, 0.0))
                    .expect("from_heisenberg: S⁻⊗S⁺ term");
                h_bond = h_bond
                    .add_scaled(&kron(&sz, &sz), C64::new(model.jz, 0.0))
                    .expect("from_heisenberg: Sz⊗Sz term");
                h_bond = h_bond
                    .add_scaled(&kron(&sz, &id), C64::new(-model.h * fl, 0.0))
                    .expect("from_heisenberg: Sz⊗I term");
                h_bond = h_bond
                    .add_scaled(&kron(&id, &sz), C64::new(-model.h * fr, 0.0))
                    .expect("from_heisenberg: I⊗Sz term");

                compute_gate(&h_bond, d, dt, imaginary)
            })
            .collect();

        TebdGates {
            gates,
            n_sites: n,
            phys_dim: d,
        }
    }
}

/// Exponentiate a two-site bond Hamiltonian (d²×d² Hermitian matrix) into a
/// gate tensor [s1_out, s2_out, s1_in, s2_in].
///
/// Uses the spectral decomposition H = V diag(e) V†, so
/// e^{−i δt H} = V diag(e^{−i δt e_k}) V†.
fn compute_gate(h_bond: &Operator, d: usize, dt: f64, imaginary: bool) -> Array4<C64> {
    let eig = quantars_linalg::eigh(h_bond.data())
        .expect("compute_gate: bond Hamiltonian eigendecomposition failed");
    let v = &eig.eigenvectors; // columns are eigenvectors
    let n = d * d;

    // Phases / decay factors per eigenvalue.
    let f: Vec<C64> = eig
        .eigenvalues
        .iter()
        .map(|&e| {
            if imaginary {
                C64::new((-dt * e).exp(), 0.0)
            } else {
                // e^{−i dt e} = cos(dt·e) − i sin(dt·e)
                C64::new((dt * e).cos(), -(dt * e).sin())
            }
        })
        .collect();

    // U[r, c] = Σ_k V[r, k] f_k conj(V[c, k])
    let mut u = Array2::<C64>::zeros((n, n));
    for r in 0..n {
        for c in 0..n {
            let mut acc = C64::new(0.0, 0.0);
            for k in 0..n {
                acc += v[(r, k)] * f[k] * v[(c, k)].conj();
            }
            u[(r, c)] = acc;
        }
    }

    // Reshape into [s1_out, s2_out, s1_in, s2_in].
    let mut gate = Array4::<C64>::zeros((d, d, d, d));
    for s1o in 0..d {
        for s2o in 0..d {
            for s1i in 0..d {
                for s2i in 0..d {
                    gate[(s1o, s2o, s1i, s2i)] = u[(s1o * d + s2o, s1i * d + s2i)];
                }
            }
        }
    }
    gate
}

/// Evolve `initial_state` with first-order Trotter TEBD.
///
/// # Example
/// ```ignore
/// let model = Ising1D::new(8, 1.0, 0.5);
/// let gates = TebdGates::from_ising(&model, 0.05, true);
/// let config = TebdConfig { dt: 0.05, n_steps: 200, imaginary_time: true, ..Default::default() };
/// let result = tebd(initial, &gates, &config)?;
/// ```
pub fn tebd(initial_state: Mps, gates: &TebdGates, config: &TebdConfig) -> Result<TebdResult> {
    let n = initial_state.n_sites();
    if n != gates.n_sites {
        return Err(QuantaError::DimensionMessage(format!(
            "tebd: MPS has {} sites but gates were built for {}",
            n, gates.n_sites
        )));
    }
    if initial_state.phys_dim() != gates.phys_dim {
        return Err(QuantaError::DimensionMessage(format!(
            "tebd: phys_dim mismatch: MPS={} gates={}",
            initial_state.phys_dim(),
            gates.phys_dim
        )));
    }

    let mut mps = initial_state;

    for _ in 0..config.n_steps {
        // Even bonds, then odd bonds (first-order Trotter).
        for i in (0..n - 1).step_by(2) {
            apply_gate_to_bond(&mut mps, &gates.gates[i], i, config.chi_max, config.tol)?;
        }
        for i in (1..n - 1).step_by(2) {
            apply_gate_to_bond(&mut mps, &gates.gates[i], i, config.chi_max, config.tol)?;
        }

        if config.imaginary_time {
            // e^{−τH} is not unitary: re-normalize each step.
            let norm = mps.norm();
            if norm > 0.0 {
                let inv = C64::new(1.0 / norm, 0.0);
                mps.site_tensor_mut(0).mapv_inplace(|x| x * inv);
            }
        }
    }

    Ok(TebdResult {
        time: config.dt * config.n_steps as f64,
        state: mps,
    })
}

/// Apply a two-site gate to the bond (site, site+1) and truncate by SVD.
/// Returns the relative truncation error of this bond update.
fn apply_gate_to_bond(
    mps: &mut Mps,
    gate: &Array4<C64>,
    site: usize,
    chi_max: usize,
    tol: f64,
) -> Result<f64> {
    let d = mps.phys_dim();
    let (chi_l, _, chi_mid) = mps.site_tensor(site).dim();
    let (_, _, chi_r) = mps.site_tensor(site + 1).dim();
    let zero = C64::new(0.0, 0.0);

    // Θ[a, s1, s2, b] = Σ_c A[site][a,s1,c] · A[site+1][c,s2,b]
    let a1 = mps.site_tensor(site);
    let a2 = mps.site_tensor(site + 1);
    let mut theta = vec![zero; chi_l * d * d * chi_r];
    for a in 0..chi_l {
        for s1 in 0..d {
            for c in 0..chi_mid {
                let v1 = a1[(a, s1, c)];
                if v1 == zero {
                    continue;
                }
                for s2 in 0..d {
                    for b in 0..chi_r {
                        theta[((a * d + s1) * d + s2) * chi_r + b] += v1 * a2[(c, s2, b)];
                    }
                }
            }
        }
    }

    // Θ'[a, s1', s2', b] = Σ_{s1,s2} gate[s1', s2', s1, s2] · Θ[a, s1, s2, b],
    // reshaped directly into the SVD matrix [(a s1'), (s2' b)].
    let mut m = Array2::<C64>::zeros((chi_l * d, d * chi_r));
    for s1o in 0..d {
        for s2o in 0..d {
            for s1 in 0..d {
                for s2 in 0..d {
                    let g = gate[(s1o, s2o, s1, s2)];
                    if g == zero {
                        continue;
                    }
                    for a in 0..chi_l {
                        for b in 0..chi_r {
                            m[(a * d + s1o, s2o * chi_r + b)] +=
                                g * theta[((a * d + s1) * d + s2) * chi_r + b];
                        }
                    }
                }
            }
        }
    }

    let svd = truncated_svd(&m, chi_max)?;

    // Drop singular values below tol·s_max on top of the chi_max cap.
    let s_max = svd.s.first().copied().unwrap_or(0.0);
    let k = svd
        .s
        .iter()
        .take_while(|&&v| v > tol * s_max)
        .count()
        .max(1);

    let total_weight: f64 = svd.s.iter().map(|&v| v * v).sum();
    let kept_weight: f64 = svd.s.iter().take(k).map(|&v| v * v).sum();
    let trunc_error = if total_weight > 0.0 {
        ((total_weight - kept_weight).max(0.0) / total_weight).sqrt()
    } else {
        0.0
    };

    let mut a_new = Array3::<C64>::zeros((chi_l, d, k));
    let mut b_new = Array3::<C64>::zeros((k, d, chi_r));
    for c in 0..k {
        let sc = C64::new(svd.s[c], 0.0);
        for s1 in 0..d {
            for a in 0..chi_l {
                a_new[(a, s1, c)] = svd.u[(a * d + s1, c)];
            }
        }
        for s2 in 0..d {
            for b in 0..chi_r {
                b_new[(c, s2, b)] = sc * svd.vh[(c, s2 * chi_r + b)];
            }
        }
    }
    *mps.site_tensor_mut(site) = a_new;
    *mps.site_tensor_mut(site + 1) = b_new;

    Ok(trunc_error)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Ising1D;
    use ndarray::Array1;

    fn all_up_state(n: usize) -> Mps {
        let s0 = Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
        Mps::product_state(&vec![s0; n])
    }

    #[test]
    fn test_real_time_preserves_norm() {
        let model = Ising1D::new(4, 1.0, 0.5);
        let gates = TebdGates::from_ising(&model, 0.05, false);
        let config = TebdConfig {
            dt: 0.05,
            n_steps: 20,
            chi_max: 16,
            tol: 1e-12,
            imaginary_time: false,
        };
        let result = tebd(all_up_state(4), &gates, &config).unwrap();
        let norm = result.state.norm();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "unitary evolution must preserve the norm, got {}",
            norm
        );
    }

    #[test]
    fn test_imaginary_time_finds_ground_state() {
        let model = Ising1D::new(4, 1.0, 0.5);
        let mpo = model.to_mpo();

        // Exact ground energy via full diagonalization.
        let exact = quantars_linalg::eigh(model.full_hamiltonian().data())
            .unwrap()
            .eigenvalues[0];

        let dt = 0.05;
        let gates = TebdGates::from_ising(&model, dt, true);
        let config = TebdConfig {
            dt,
            n_steps: 400,
            chi_max: 16,
            tol: 1e-12,
            imaginary_time: true,
        };
        let result = tebd(all_up_state(4), &gates, &config).unwrap();

        let energy = mpo.expectation(&result.state).unwrap().re / result.state.norm_sq();
        assert!(
            (energy - exact).abs() < 1e-2,
            "imaginary-time TEBD energy {} too far from exact {}",
            energy,
            exact
        );
    }
}
