//! Two-site DMRG (Density Matrix Renormalization Group) ground-state search.
//!
//! # Mathematical description
//!
//! Variationally minimizes E = ⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩ over MPS |ψ⟩ of bounded bond
//! dimension χ, where H is given as an MPO. At each step the two-site tensor
//! Θ[χ_L, d, d, χ_R] is optimized by finding the lowest eigenpair of the
//! effective Hamiltonian H_eff = L · W_i · W_{i+1} · R (Lanczos), then split
//! back into two site tensors by a truncated SVD.
//!
//! # Complexity
//!
//! O(N · χ³ · w · d² + N · χ² · w² · d³) per sweep, where N = sites,
//! χ = bond dimension, w = MPO bond dimension, d = physical dimension.
//!
//! # References
//!
//! - S. R. White, Phys. Rev. Lett. 69, 2863 (1992).
//! - U. Schollwöck, "The density-matrix renormalization group in the age of
//!   matrix product states", Annals of Physics 326, 96 (2011).
//!
//! # Numerical precision
//!
//! Energy converges to the exact ground state within the variational manifold;
//! for gapped 1D systems the error decreases exponentially with χ. The
//! per-sweep stopping criterion is |E_new − E_old| < `tol`.

use ndarray::{Array1, Array2, Array3, Array4};
use quantars_core::{QuantaError, Result};
use quantars_linalg::{lanczos_eig, truncated_svd};
use quantars_tensor::{Mpo, Mps};

use crate::C64;

/// Configuration for the DMRG ground-state search.
pub struct DmrgConfig {
    /// Maximum MPS bond dimension.
    pub chi_max: usize,
    /// Number of full sweeps (left→right→left counts as one sweep).
    pub n_sweeps: usize,
    /// Convergence tolerance on the sweep-to-sweep energy difference.
    pub tol: f64,
    /// Maximum Lanczos iterations per two-site optimization.
    pub lanczos_max_iter: usize,
    /// Lanczos eigenvalue convergence tolerance.
    pub lanczos_tol: f64,
}

impl Default for DmrgConfig {
    fn default() -> Self {
        DmrgConfig {
            chi_max: 32,
            n_sweeps: 10,
            tol: 1e-10,
            lanczos_max_iter: 100,
            lanczos_tol: 1e-12,
        }
    }
}

/// Result of a DMRG run.
pub struct DmrgResult {
    /// Final ground-state energy estimate.
    pub energy: f64,
    /// Optimized ground-state MPS.
    pub state: Mps,
    /// Number of sweeps actually performed.
    pub sweeps_done: usize,
    /// Energy after each sweep.
    pub energies: Vec<f64>,
}

/// Run two-site DMRG to find the ground state of `hamiltonian`.
///
/// # Example
/// ```ignore
/// let model = Ising1D::new(8, 1.0, 0.5);
/// let result = dmrg(&model.to_mpo(), &DmrgConfig::default())?;
/// println!("E0 = {}", result.energy);
/// ```
pub fn dmrg(hamiltonian: &Mpo, config: &DmrgConfig) -> Result<DmrgResult> {
    let n = hamiltonian.n_sites();
    let d = hamiltonian.phys_dim();
    if n < 2 {
        return Err(QuantaError::InvalidState(
            "dmrg: need at least 2 sites".into(),
        ));
    }

    // Random right-canonical starting state. Two-site DMRG grows the bond
    // dimension automatically, so a small initial χ is sufficient.
    let mut rng = rand::rng();
    let chi_init = config.chi_max.clamp(2, 8);
    let mut mps = Mps::random(n, d, chi_init, &mut rng);
    mps.canonicalize_right(0)?;

    // Environments: left[i] contracts sites 0..i, right[i] contracts sites i..n.
    // Layout: [bra bond, MPO bond, ket bond]. left[0] and right[n] are trivial.
    let mut left: Vec<Array3<C64>> = vec![trivial_env(); n + 1];
    let mut right: Vec<Array3<C64>> = vec![trivial_env(); n + 1];
    for i in (2..n).rev() {
        right[i] = update_right_env(
            &right[i + 1],
            mps.site_tensor(i),
            hamiltonian.site_tensor(i),
        );
    }

    let mut energies = Vec::with_capacity(config.n_sweeps);
    let mut last_energy = f64::INFINITY;
    let mut sweeps_done = 0;

    for sweep in 0..config.n_sweeps {
        let mut energy = last_energy;

        // Left-to-right half sweep.
        for i in 0..(n - 1) {
            energy = optimize_two_site(&mut mps, hamiltonian, &left, &right, i, config, true)?;
            left[i + 1] = update_left_env(&left[i], mps.site_tensor(i), hamiltonian.site_tensor(i));
        }

        // Right-to-left half sweep.
        for i in (0..(n - 1)).rev() {
            energy = optimize_two_site(&mut mps, hamiltonian, &left, &right, i, config, false)?;
            right[i + 1] = update_right_env(
                &right[i + 2],
                mps.site_tensor(i + 1),
                hamiltonian.site_tensor(i + 1),
            );
        }

        energies.push(energy);
        sweeps_done = sweep + 1;

        if (energy - last_energy).abs() < config.tol {
            last_energy = energy;
            break;
        }
        last_energy = energy;
    }

    Ok(DmrgResult {
        energy: last_energy,
        state: mps,
        sweeps_done,
        energies,
    })
}

// ---------------------------------------------------------------------------
// Two-site optimization
// ---------------------------------------------------------------------------

/// Optimize the two-site tensor at (site, site+1) and split it back by SVD.
/// Returns the Lanczos ground-state eigenvalue.
fn optimize_two_site(
    mps: &mut Mps,
    mpo: &Mpo,
    left: &[Array3<C64>],
    right: &[Array3<C64>],
    site: usize,
    config: &DmrgConfig,
    left_to_right: bool,
) -> Result<f64> {
    let d = mps.phys_dim();
    let chi_l = mps.site_tensor(site).dim().0;
    let chi_r = mps.site_tensor(site + 1).dim().2;
    let dim = chi_l * d * d * chi_r;

    let l_env = &left[site];
    let r_env = &right[site + 2];
    let w1 = mpo.site_tensor(site);
    let w2 = mpo.site_tensor(site + 1);

    let eig = lanczos_eig(
        |v| heff_matvec(v, l_env, r_env, w1, w2, chi_l, d, chi_r),
        dim,
        1,
        config.lanczos_max_iter.min(dim),
        config.lanczos_tol,
    )?;
    let energy = eig.eigenvalues[0];
    let theta = eig.eigenvectors.column(0);

    // Reshape Θ[(a s1), (s2 b)] and truncate.
    let mut m = Array2::<C64>::zeros((chi_l * d, d * chi_r));
    for a in 0..chi_l {
        for s1 in 0..d {
            for s2 in 0..d {
                for b in 0..chi_r {
                    m[(a * d + s1, s2 * chi_r + b)] = theta[((a * d + s1) * d + s2) * chi_r + b];
                }
            }
        }
    }
    let svd = truncated_svd(&m, config.chi_max)?;
    let k = svd.s.len();

    // Renormalize kept singular values so the state stays normalized.
    let s_norm: f64 = svd.s.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let s_kept: Vec<f64> = if s_norm > 0.0 {
        svd.s.iter().map(|&v| v / s_norm).collect()
    } else {
        svd.s.to_vec()
    };

    // Split back into site tensors; the singular values move toward the
    // direction of the sweep so the orthogonality center follows it.
    let mut a_new = Array3::<C64>::zeros((chi_l, d, k));
    let mut b_new = Array3::<C64>::zeros((k, d, chi_r));
    for c in 0..k {
        let sc = C64::new(s_kept[c], 0.0);
        for s1 in 0..d {
            for a in 0..chi_l {
                let u_val = svd.u[(a * d + s1, c)];
                a_new[(a, s1, c)] = if left_to_right { u_val } else { u_val * sc };
            }
        }
        for s2 in 0..d {
            for b in 0..chi_r {
                let v_val = svd.vh[(c, s2 * chi_r + b)];
                b_new[(c, s2, b)] = if left_to_right { sc * v_val } else { v_val };
            }
        }
    }
    *mps.site_tensor_mut(site) = a_new;
    *mps.site_tensor_mut(site + 1) = b_new;

    Ok(energy)
}

// ---------------------------------------------------------------------------
// Environment tensors
// ---------------------------------------------------------------------------

fn trivial_env() -> Array3<C64> {
    Array3::from_elem((1, 1, 1), C64::new(1.0, 0.0))
}

/// Absorb one site into the left environment.
///
/// `env[b, w, k]` → `out[b', w', k']` with
/// out[b',w',k'] = Σ env[b,w,k] · conj(A[b,s_out,b']) · W[w,w',s_in,s_out] · A[k,s_in,k']
pub(crate) fn update_left_env(env: &Array3<C64>, a: &Array3<C64>, w: &Array4<C64>) -> Array3<C64> {
    let (bl, wl_dim, kl) = env.dim();
    let (_, d, a_r) = a.dim();
    let wr_dim = w.dim().1;
    let zero = C64::new(0.0, 0.0);

    // t1[wl, k, s_out, b'] = Σ_b env[b, wl, k] · conj(A[b, s_out, b'])
    let mut t1 = vec![zero; wl_dim * kl * d * a_r];
    for b in 0..bl {
        for wl in 0..wl_dim {
            for k in 0..kl {
                let e = env[(b, wl, k)];
                if e == zero {
                    continue;
                }
                for s_out in 0..d {
                    for bp in 0..a_r {
                        t1[((wl * kl + k) * d + s_out) * a_r + bp] += e * a[(b, s_out, bp)].conj();
                    }
                }
            }
        }
    }

    // t2[w', s_in, k, b'] = Σ_{wl, s_out} W[wl, w', s_in, s_out] · t1[wl, k, s_out, b']
    let mut t2 = vec![zero; wr_dim * d * kl * a_r];
    for wl in 0..wl_dim {
        for wp in 0..wr_dim {
            for s_in in 0..d {
                for s_out in 0..d {
                    let wv = w[(wl, wp, s_in, s_out)];
                    if wv == zero {
                        continue;
                    }
                    for k in 0..kl {
                        for bp in 0..a_r {
                            t2[((wp * d + s_in) * kl + k) * a_r + bp] +=
                                wv * t1[((wl * kl + k) * d + s_out) * a_r + bp];
                        }
                    }
                }
            }
        }
    }

    // out[b', w', k'] = Σ_{k, s_in} t2[w', s_in, k, b'] · A[k, s_in, k']
    let mut out = Array3::<C64>::zeros((a_r, wr_dim, a_r));
    for wp in 0..wr_dim {
        for s_in in 0..d {
            for k in 0..kl {
                for kp in 0..a_r {
                    let a_val = a[(k, s_in, kp)];
                    if a_val == zero {
                        continue;
                    }
                    for bp in 0..a_r {
                        out[(bp, wp, kp)] += t2[((wp * d + s_in) * kl + k) * a_r + bp] * a_val;
                    }
                }
            }
        }
    }
    out
}

/// Absorb one site into the right environment.
///
/// `env[b', w', k']` → `out[b, w, k]` with
/// out[b,w,k] = Σ conj(A[b,s_out,b']) · W[w,w',s_in,s_out] · A[k,s_in,k'] · env[b',w',k']
pub(crate) fn update_right_env(env: &Array3<C64>, a: &Array3<C64>, w: &Array4<C64>) -> Array3<C64> {
    let (bp_dim, wp_dim, kp_dim) = env.dim();
    let (a_l, d, _) = a.dim();
    let wl_dim = w.dim().0;
    let zero = C64::new(0.0, 0.0);

    // t1[b, s_out, w', k'] = Σ_{b'} conj(A[b, s_out, b']) · env[b', w', k']
    let mut t1 = vec![zero; a_l * d * wp_dim * kp_dim];
    for bp in 0..bp_dim {
        for wp in 0..wp_dim {
            for kp in 0..kp_dim {
                let e = env[(bp, wp, kp)];
                if e == zero {
                    continue;
                }
                for b in 0..a_l {
                    for s_out in 0..d {
                        t1[((b * d + s_out) * wp_dim + wp) * kp_dim + kp] +=
                            a[(b, s_out, bp)].conj() * e;
                    }
                }
            }
        }
    }

    // t2[w, s_in, b, k'] = Σ_{w', s_out} W[w, w', s_in, s_out] · t1[b, s_out, w', k']
    let mut t2 = vec![zero; wl_dim * d * a_l * kp_dim];
    for wl in 0..wl_dim {
        for wp in 0..wp_dim {
            for s_in in 0..d {
                for s_out in 0..d {
                    let wv = w[(wl, wp, s_in, s_out)];
                    if wv == zero {
                        continue;
                    }
                    for b in 0..a_l {
                        for kp in 0..kp_dim {
                            t2[((wl * d + s_in) * a_l + b) * kp_dim + kp] +=
                                wv * t1[((b * d + s_out) * wp_dim + wp) * kp_dim + kp];
                        }
                    }
                }
            }
        }
    }

    // out[b, w, k] = Σ_{k', s_in} t2[w, s_in, b, k'] · A[k, s_in, k']
    let mut out = Array3::<C64>::zeros((a_l, wl_dim, a_l));
    for wl in 0..wl_dim {
        for s_in in 0..d {
            for k in 0..a_l {
                for kp in 0..kp_dim {
                    let a_val = a[(k, s_in, kp)];
                    if a_val == zero {
                        continue;
                    }
                    for b in 0..a_l {
                        out[(b, wl, k)] += t2[((wl * d + s_in) * a_l + b) * kp_dim + kp] * a_val;
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Effective Hamiltonian matrix-vector product
// ---------------------------------------------------------------------------

/// H_eff · Θ where Θ is flattened as [χ_L, d, d, χ_R] (row-major).
///
/// out[a',s1',s2',b'] = Σ L[a',wl,a] · W1[wl,wm,s1,s1'] · W2[wm,wr,s2,s2']
///                        · R[b',wr,b] · Θ[a,s1,s2,b]
#[allow(clippy::too_many_arguments)]
pub(crate) fn heff_matvec(
    theta: &Array1<C64>,
    l_env: &Array3<C64>,
    r_env: &Array3<C64>,
    w1: &Array4<C64>,
    w2: &Array4<C64>,
    chi_l: usize,
    d: usize,
    chi_r: usize,
) -> Array1<C64> {
    let (bl_dim, wl_dim, kl_dim) = l_env.dim();
    let (br_dim, wr_dim, _kr_dim) = r_env.dim();
    let wm_dim = w1.dim().1;
    let zero = C64::new(0.0, 0.0);

    // Stage 1: t1[wl, a', s1, s2, b] = Σ_a L[a', wl, a] · Θ[a, s1, s2, b]
    let mut t1 = vec![zero; wl_dim * bl_dim * d * d * chi_r];
    for ap in 0..bl_dim {
        for wl in 0..wl_dim {
            for a in 0..kl_dim {
                let l_val = l_env[(ap, wl, a)];
                if l_val == zero {
                    continue;
                }
                for s1 in 0..d {
                    for s2 in 0..d {
                        for b in 0..chi_r {
                            t1[(((wl * bl_dim + ap) * d + s1) * d + s2) * chi_r + b] +=
                                l_val * theta[((a * d + s1) * d + s2) * chi_r + b];
                        }
                    }
                }
            }
        }
    }

    // Stage 2: t2[wm, a', s1', s2, b] = Σ_{wl, s1} W1[wl, wm, s1, s1'] · t1[wl, a', s1, s2, b]
    let mut t2 = vec![zero; wm_dim * bl_dim * d * d * chi_r];
    for wl in 0..wl_dim {
        for wm in 0..wm_dim {
            for s1 in 0..d {
                for s1o in 0..d {
                    let wv = w1[(wl, wm, s1, s1o)];
                    if wv == zero {
                        continue;
                    }
                    for ap in 0..bl_dim {
                        for s2 in 0..d {
                            for b in 0..chi_r {
                                t2[(((wm * bl_dim + ap) * d + s1o) * d + s2) * chi_r + b] +=
                                    wv * t1[(((wl * bl_dim + ap) * d + s1) * d + s2) * chi_r + b];
                            }
                        }
                    }
                }
            }
        }
    }

    // Stage 3: t3[wr, a', s1', s2', b] = Σ_{wm, s2} W2[wm, wr, s2, s2'] · t2[wm, a', s1', s2, b]
    let mut t3 = vec![zero; wr_dim * bl_dim * d * d * chi_r];
    for wm in 0..wm_dim {
        for wr in 0..wr_dim {
            for s2 in 0..d {
                for s2o in 0..d {
                    let wv = w2[(wm, wr, s2, s2o)];
                    if wv == zero {
                        continue;
                    }
                    for ap in 0..bl_dim {
                        for s1o in 0..d {
                            for b in 0..chi_r {
                                t3[(((wr * bl_dim + ap) * d + s1o) * d + s2o) * chi_r + b] +=
                                    wv * t2[(((wm * bl_dim + ap) * d + s1o) * d + s2) * chi_r + b];
                            }
                        }
                    }
                }
            }
        }
    }

    // Stage 4: out[a', s1', s2', b'] = Σ_{wr, b} t3[wr, a', s1', s2', b] · R[b', wr, b]
    let mut out = Array1::<C64>::zeros(chi_l * d * d * chi_r);
    for bp in 0..br_dim {
        for wr in 0..wr_dim {
            for b in 0..chi_r {
                let r_val = r_env[(bp, wr, b)];
                if r_val == zero {
                    continue;
                }
                for ap in 0..bl_dim {
                    for s1o in 0..d {
                        for s2o in 0..d {
                            out[((ap * d + s1o) * d + s2o) * chi_r + bp] +=
                                t3[(((wr * bl_dim + ap) * d + s1o) * d + s2o) * chi_r + b] * r_val;
                        }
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
    use crate::models::{HeisenbergXXZ, Ising1D};

    /// Exact ground-state energy by full diagonalization (small systems only).
    fn exact_ground_energy(h: &quantars_core::Operator) -> f64 {
        let eig = quantars_linalg::eigh(h.data()).unwrap();
        eig.eigenvalues[0]
    }

    #[test]
    fn test_dmrg_ising_matches_exact() {
        let model = Ising1D::new(4, 1.0, 0.5);
        let exact = exact_ground_energy(&model.full_hamiltonian());

        let config = DmrgConfig {
            chi_max: 16,
            n_sweeps: 12,
            ..Default::default()
        };
        let result = dmrg(&model.to_mpo(), &config).unwrap();

        assert!(
            (result.energy - exact).abs() < 1e-7,
            "DMRG energy {} != exact {}",
            result.energy,
            exact
        );
    }

    #[test]
    fn test_dmrg_heisenberg_matches_exact() {
        let model = HeisenbergXXZ::heisenberg(4, 1.0);
        let exact = exact_ground_energy(&model.full_hamiltonian());

        let config = DmrgConfig {
            chi_max: 16,
            n_sweeps: 12,
            ..Default::default()
        };
        let result = dmrg(&model.to_mpo(), &config).unwrap();

        assert!(
            (result.energy - exact).abs() < 1e-7,
            "DMRG energy {} != exact {}",
            result.energy,
            exact
        );
    }

    #[test]
    fn test_dmrg_energy_matches_mpo_expectation() {
        let model = Ising1D::new(6, 1.0, 1.0);
        let mpo = model.to_mpo();
        let result = dmrg(&mpo, &DmrgConfig::default()).unwrap();

        let exp = mpo.expectation(&result.state).unwrap().re;
        let norm_sq = result.state.norm_sq();
        assert!(
            (result.energy - exp / norm_sq).abs() < 1e-6,
            "Lanczos energy {} != ⟨ψ|H|ψ⟩/⟨ψ|ψ⟩ = {}",
            result.energy,
            exp / norm_sq
        );
    }
}
