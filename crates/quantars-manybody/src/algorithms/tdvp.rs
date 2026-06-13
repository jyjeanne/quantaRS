//! Two-site TDVP (Time-Dependent Variational Principle) for MPS real-time
//! evolution.
//!
//! # Mathematical description
//!
//! Integrates the Schrödinger equation projected onto the MPS manifold,
//! i d|ψ⟩/dt = P_{T_ψ} H |ψ⟩, using the symmetric two-site sweeping scheme:
//! each two-site block Θ_{i,i+1} is evolved forward by exp(−i·δt/2·H_eff²),
//! split by a truncated SVD, and the single-site center is evolved backward by
//! exp(+i·δt/2·H_eff¹) to cancel the double counting. A left→right plus
//! right→left sweep advances the state by one full step δt.
//!
//! Unlike single-site TDVP, the two-site variant grows the bond dimension
//! dynamically (capped at `chi_max`), so product states are valid inputs.
//!
//! # Complexity
//!
//! O(N · m · χ³ · w · d²) per sweep, with m the Krylov depth of the local
//! exponentials (typically 10–20).
//!
//! # References
//!
//! - J. Haegeman et al., Phys. Rev. B 94, 165116 (2016).
//! - S. Paeckel et al., "Time-evolution methods for matrix-product states",
//!   Annals of Physics 411, 167998 (2019).
//!
//! # Numerical precision
//!
//! Time-splitting error is O(δt²) globally (symmetric scheme); truncation
//! error is controlled by `chi_max`. Within an exact manifold (χ large
//! enough) the only error is the splitting error.

use ndarray::{Array1, Array2, Array3, Array4};
use quantars_core::{QuantaError, Result};
use quantars_linalg::{krylov_expv, truncated_svd};
use quantars_tensor::{Mpo, Mps};

use super::dmrg::{heff_matvec, update_left_env, update_right_env};
use crate::C64;

/// Configuration for two-site TDVP evolution.
pub struct TdvpConfig {
    /// Time step per full (left→right→left) sweep.
    pub dt: f64,
    /// Number of time steps.
    pub n_steps: usize,
    /// Maximum MPS bond dimension.
    pub chi_max: usize,
    /// Maximum Krylov depth for the local exponentials.
    pub krylov_max: usize,
    /// Convergence tolerance of the Krylov exponentials.
    pub krylov_tol: f64,
}

impl Default for TdvpConfig {
    fn default() -> Self {
        TdvpConfig {
            dt: 0.01,
            n_steps: 100,
            chi_max: 32,
            krylov_max: 25,
            krylov_tol: 1e-12,
        }
    }
}

/// Result of a TDVP evolution.
pub struct TdvpResult {
    /// Evolved MPS (normalized).
    pub state: Mps,
    /// Total evolved time (dt · n_steps).
    pub time: f64,
}

/// Evolve `initial_state` under the MPO `hamiltonian` for
/// `config.n_steps · config.dt` of real time.
///
/// # Example
/// ```ignore
/// let model = Ising1D::new(8, 1.0, 1.0);
/// let result = tdvp(initial, &model.to_mpo(), &TdvpConfig::default())?;
/// ```
pub fn tdvp(initial_state: Mps, hamiltonian: &Mpo, config: &TdvpConfig) -> Result<TdvpResult> {
    let n = hamiltonian.n_sites();
    let d = hamiltonian.phys_dim();
    if initial_state.n_sites() != n {
        return Err(QuantaError::DimensionMessage(format!(
            "tdvp: MPS has {} sites, MPO has {}",
            initial_state.n_sites(),
            n
        )));
    }
    if initial_state.phys_dim() != d {
        return Err(QuantaError::DimensionMessage(format!(
            "tdvp: phys_dim mismatch: MPS={} MPO={}",
            initial_state.phys_dim(),
            d
        )));
    }
    if n < 2 {
        return Err(QuantaError::InvalidState(
            "tdvp: need at least 2 sites".into(),
        ));
    }

    let mut mps = initial_state;
    mps.mixed_canonical(0)?;

    // Environments as in DMRG: left[i] = sites 0..i, right[i] = sites i..n,
    // layout [bra bond, MPO bond, ket bond].
    let mut left: Vec<Array3<C64>> = vec![trivial_env(); n + 1];
    let mut right: Vec<Array3<C64>> = vec![trivial_env(); n + 1];
    for i in (2..n).rev() {
        right[i] = update_right_env(
            &right[i + 1],
            mps.site_tensor(i),
            hamiltonian.site_tensor(i),
        );
    }

    let half = config.dt / 2.0;
    let fwd = C64::new(0.0, -half); // exp(−i·dt/2·H)
    let bwd = C64::new(0.0, half); // exp(+i·dt/2·H)

    for _ in 0..config.n_steps {
        // ---- Left-to-right half sweep ----
        for i in 0..(n - 1) {
            evolve_two_site(&mut mps, hamiltonian, &left, &right, i, fwd, config, true)?;
            left[i + 1] = update_left_env(&left[i], mps.site_tensor(i), hamiltonian.site_tensor(i));

            if i < n - 2 {
                evolve_one_site(&mut mps, hamiltonian, &left, &right, i + 1, bwd, config)?;
            }
        }

        // ---- Right-to-left half sweep ----
        for i in (0..(n - 1)).rev() {
            evolve_two_site(&mut mps, hamiltonian, &left, &right, i, fwd, config, false)?;
            right[i + 1] = update_right_env(
                &right[i + 2],
                mps.site_tensor(i + 1),
                hamiltonian.site_tensor(i + 1),
            );

            if i > 0 {
                evolve_one_site(&mut mps, hamiltonian, &left, &right, i, bwd, config)?;
            }
        }
    }

    Ok(TdvpResult {
        time: config.dt * config.n_steps as f64,
        state: mps,
    })
}

fn trivial_env() -> Array3<C64> {
    Array3::from_elem((1, 1, 1), C64::new(1.0, 0.0))
}

/// Evolve the two-site block (site, site+1) by exp(c·H_eff²) and split it
/// back with a truncated SVD. The orthogonality center moves with the sweep.
#[allow(clippy::too_many_arguments)]
fn evolve_two_site(
    mps: &mut Mps,
    mpo: &Mpo,
    left: &[Array3<C64>],
    right: &[Array3<C64>],
    site: usize,
    c: C64,
    config: &TdvpConfig,
    left_to_right: bool,
) -> Result<()> {
    let d = mps.phys_dim();
    let (chi_l, _, chi_mid) = mps.site_tensor(site).dim();
    let (_, _, chi_r) = mps.site_tensor(site + 1).dim();

    // Θ[a, s1, s2, b] = Σ_c A[site][a,s1,c] · A[site+1][c,s2,b], flattened.
    let a1 = mps.site_tensor(site);
    let a2 = mps.site_tensor(site + 1);
    let mut theta = Array1::<C64>::zeros(chi_l * d * d * chi_r);
    for a in 0..chi_l {
        for s1 in 0..d {
            for m in 0..chi_mid {
                let v1 = a1[(a, s1, m)];
                if v1 == C64::new(0.0, 0.0) {
                    continue;
                }
                for s2 in 0..d {
                    for b in 0..chi_r {
                        theta[((a * d + s1) * d + s2) * chi_r + b] += v1 * a2[(m, s2, b)];
                    }
                }
            }
        }
    }

    let l_env = &left[site];
    let r_env = &right[site + 2];
    let w1 = mpo.site_tensor(site);
    let w2 = mpo.site_tensor(site + 1);

    let theta_t = krylov_expv(
        |v| heff_matvec(v, l_env, r_env, w1, w2, chi_l, d, chi_r),
        &theta,
        c,
        config.krylov_max,
        config.krylov_tol,
    )?;

    // SVD split with truncation.
    let mut m = Array2::<C64>::zeros((chi_l * d, d * chi_r));
    for a in 0..chi_l {
        for s1 in 0..d {
            for s2 in 0..d {
                for b in 0..chi_r {
                    m[(a * d + s1, s2 * chi_r + b)] = theta_t[((a * d + s1) * d + s2) * chi_r + b];
                }
            }
        }
    }
    let svd = truncated_svd(&m, config.chi_max)?;
    let k = svd.s.len();

    // Renormalize so truncation does not shrink the state norm.
    let s_norm: f64 = svd.s.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let s_kept: Vec<f64> = if s_norm > 0.0 {
        svd.s.iter().map(|&v| v / s_norm).collect()
    } else {
        svd.s.to_vec()
    };

    let mut a_new = Array3::<C64>::zeros((chi_l, d, k));
    let mut b_new = Array3::<C64>::zeros((k, d, chi_r));
    for col in 0..k {
        let sc = C64::new(s_kept[col], 0.0);
        for s1 in 0..d {
            for a in 0..chi_l {
                let u_val = svd.u[(a * d + s1, col)];
                a_new[(a, s1, col)] = if left_to_right { u_val } else { u_val * sc };
            }
        }
        for s2 in 0..d {
            for b in 0..chi_r {
                let v_val = svd.vh[(col, s2 * chi_r + b)];
                b_new[(col, s2, b)] = if left_to_right { sc * v_val } else { v_val };
            }
        }
    }
    *mps.site_tensor_mut(site) = a_new;
    *mps.site_tensor_mut(site + 1) = b_new;
    Ok(())
}

/// Evolve the single-site center tensor at `site` by exp(c·H_eff¹)
/// (the backward half-step of the symmetric scheme).
fn evolve_one_site(
    mps: &mut Mps,
    mpo: &Mpo,
    left: &[Array3<C64>],
    right: &[Array3<C64>],
    site: usize,
    c: C64,
    config: &TdvpConfig,
) -> Result<()> {
    let d = mps.phys_dim();
    let (chi_l, _, chi_r) = mps.site_tensor(site).dim();

    let mut theta = Array1::<C64>::zeros(chi_l * d * chi_r);
    {
        let t = mps.site_tensor(site);
        for a in 0..chi_l {
            for s in 0..d {
                for b in 0..chi_r {
                    theta[(a * d + s) * chi_r + b] = t[(a, s, b)];
                }
            }
        }
    }

    let l_env = &left[site];
    let r_env = &right[site + 1];
    let w = mpo.site_tensor(site);

    let theta_t = krylov_expv(
        |v| heff1_matvec(v, l_env, r_env, w, chi_l, d, chi_r),
        &theta,
        c,
        config.krylov_max,
        config.krylov_tol,
    )?;

    let mut t_new = Array3::<C64>::zeros((chi_l, d, chi_r));
    for a in 0..chi_l {
        for s in 0..d {
            for b in 0..chi_r {
                t_new[(a, s, b)] = theta_t[(a * d + s) * chi_r + b];
            }
        }
    }
    *mps.site_tensor_mut(site) = t_new;
    Ok(())
}

/// Single-site effective Hamiltonian applied to θ flattened as [χ_L, d, χ_R]:
///
/// out[a', s', b'] = Σ L[a', wl, a] · W[wl, wr, s, s'] · R[b', wr, b] · θ[a, s, b]
fn heff1_matvec(
    theta: &Array1<C64>,
    l_env: &Array3<C64>,
    r_env: &Array3<C64>,
    w: &Array4<C64>,
    chi_l: usize,
    d: usize,
    chi_r: usize,
) -> Array1<C64> {
    let (bl_dim, wl_dim, kl_dim) = l_env.dim();
    let (br_dim, wr_dim, _) = r_env.dim();
    let zero = C64::new(0.0, 0.0);

    // Stage 1: t1[wl, a', s, b] = Σ_a L[a', wl, a] · θ[a, s, b]
    let mut t1 = vec![zero; wl_dim * bl_dim * d * chi_r];
    for ap in 0..bl_dim {
        for wl in 0..wl_dim {
            for a in 0..kl_dim {
                let l_val = l_env[(ap, wl, a)];
                if l_val == zero {
                    continue;
                }
                for s in 0..d {
                    for b in 0..chi_r {
                        t1[((wl * bl_dim + ap) * d + s) * chi_r + b] +=
                            l_val * theta[(a * d + s) * chi_r + b];
                    }
                }
            }
        }
    }

    // Stage 2: t2[wr, a', s', b] = Σ_{wl, s} W[wl, wr, s, s'] · t1[wl, a', s, b]
    let mut t2 = vec![zero; wr_dim * bl_dim * d * chi_r];
    for wl in 0..wl_dim {
        for wr in 0..wr_dim {
            for s in 0..d {
                for so in 0..d {
                    let wv = w[(wl, wr, s, so)];
                    if wv == zero {
                        continue;
                    }
                    for ap in 0..bl_dim {
                        for b in 0..chi_r {
                            t2[((wr * bl_dim + ap) * d + so) * chi_r + b] +=
                                wv * t1[((wl * bl_dim + ap) * d + s) * chi_r + b];
                        }
                    }
                }
            }
        }
    }

    // Stage 3: out[a', s', b'] = Σ_{wr, b} t2[wr, a', s', b] · R[b', wr, b]
    let mut out = Array1::<C64>::zeros(chi_l * d * chi_r);
    for bp in 0..br_dim {
        for wr in 0..wr_dim {
            for b in 0..chi_r {
                let r_val = r_env[(bp, wr, b)];
                if r_val == zero {
                    continue;
                }
                for ap in 0..bl_dim {
                    for so in 0..d {
                        out[(ap * d + so) * chi_r + bp] +=
                            t2[((wr * bl_dim + ap) * d + so) * chi_r + b] * r_val;
                    }
                }
            }
        }
    }
    out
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

    /// Exact dense evolution: ψ(t) = V·exp(−iλt)·V†·ψ(0).
    fn exact_evolve(h: &quantars_core::Operator, psi0: &Array1<C64>, t: f64) -> Array1<C64> {
        let eig = quantars_linalg::eigh(h.data()).unwrap();
        let v = &eig.eigenvectors;
        let n = psi0.len();
        let mut out = Array1::<C64>::zeros(n);
        for k in 0..n {
            let mut proj = C64::new(0.0, 0.0);
            for r in 0..n {
                proj += v[(r, k)].conj() * psi0[r];
            }
            let phase = C64::new(0.0, -eig.eigenvalues[k] * t).exp();
            for r in 0..n {
                out[r] += v[(r, k)] * phase * proj;
            }
        }
        out
    }

    #[test]
    fn test_tdvp_matches_exact_evolution() {
        let model = Ising1D::new(4, 1.0, 1.0);
        let mpo = model.to_mpo();
        let t_final = 0.5;

        let config = TdvpConfig {
            dt: 0.0125,
            n_steps: 40,
            chi_max: 16,
            ..Default::default()
        };
        let result = tdvp(all_up_state(4), &mpo, &config).unwrap();

        // Exact reference.
        let psi0 = all_up_state(4).to_state_vector();
        let psi_exact = exact_evolve(&model.full_hamiltonian(), &psi0, t_final);
        let psi_tdvp = result.state.to_state_vector();

        // Fidelity |⟨ψ_exact|ψ_tdvp⟩| should be 1 up to O(dt²) splitting error.
        let overlap: C64 = psi_exact
            .iter()
            .zip(psi_tdvp.iter())
            .map(|(a, b)| a.conj() * b)
            .sum();
        let fidelity = overlap.norm();
        assert!(
            fidelity > 0.9999,
            "TDVP fidelity {} too low vs exact evolution",
            fidelity
        );

        // Local observable agreement.
        let z = ndarray::array![
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            [C64::new(0.0, 0.0), C64::new(-1.0, 0.0)]
        ];
        let z_tdvp = result.state.expectation_single_site(0, &z).unwrap().re;
        let z_exact: f64 = {
            let mut acc = C64::new(0.0, 0.0);
            // ⟨Z_0⟩ on the exact state: Z acts on the most significant qubit.
            let half = psi_exact.len() / 2;
            for (i, c) in psi_exact.iter().enumerate() {
                let sign = if i < half { 1.0 } else { -1.0 };
                acc += C64::new(sign, 0.0) * c.conj() * c;
            }
            acc.re
        };
        assert!(
            (z_tdvp - z_exact).abs() < 2e-3,
            "⟨Z_0⟩: TDVP {} vs exact {}",
            z_tdvp,
            z_exact
        );
    }

    #[test]
    fn test_tdvp_preserves_norm_and_energy() {
        let model = Ising1D::new(6, 1.0, 0.7);
        let mpo = model.to_mpo();

        let initial = all_up_state(6);
        let e0 = mpo.expectation(&initial).unwrap().re;

        let config = TdvpConfig {
            dt: 0.02,
            n_steps: 25, // T = 0.5
            chi_max: 24,
            ..Default::default()
        };
        let result = tdvp(initial, &mpo, &config).unwrap();

        let norm = result.state.norm();
        assert!(
            (norm - 1.0).abs() < 1e-8,
            "TDVP must preserve the norm, got {}",
            norm
        );

        // Energy is conserved under unitary evolution with a time-independent H.
        let e_t = mpo.expectation(&result.state).unwrap().re / result.state.norm_sq();
        assert!(
            (e_t - e0).abs() < 1e-3,
            "energy drifted: E(0) = {}, E(T) = {}",
            e0,
            e_t
        );
    }
}
