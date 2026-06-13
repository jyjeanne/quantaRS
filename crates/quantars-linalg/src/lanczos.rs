//! Lanczos algorithm with full re-orthogonalization for finding the lowest
//! eigenvalue-eigenvector pairs of a large Hermitian operator.
//!
//! Typical use (DMRG ground-state search):
//! ```ignore
//! let result = lanczos_eig(|v| hamiltonian.matvec(v), dim, 1, 200, 1e-10)?;
//! ```

use crate::backend::EighResult;
use crate::{C64, QuantaError, Result};
use ndarray::{Array1, Array2};

// ---------------------------------------------------------------------------
// Real symmetric tridiagonal QL with implicit Wilkinson shift
// ---------------------------------------------------------------------------

/// Diagonalise an n×n real symmetric tridiagonal matrix given by its diagonal
/// `alpha` and sub/super-diagonal `beta` (length n-1).
///
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending order.
/// `eigenvectors[i]` has length n and is the i-th eigenvector column.
///
/// Faithful 0-based port of the Numerical Recipes `tqli` QL algorithm
/// (Press et al., 3rd ed., §11.3).
fn tridiag_eig(alpha: &[f64], beta: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = alpha.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    if n == 1 {
        return (vec![alpha[0]], vec![vec![1.0]]);
    }

    let mut d = alpha.to_vec(); // diagonal → will hold eigenvalues
    // e: sub-diagonal in positions 0..n-1, with e[n-1] = 0 as sentinel.
    let mut e: Vec<f64> = {
        let mut v = vec![0.0f64; n];
        v[..(n - 1)].copy_from_slice(&beta[..(n - 1)]);
        v
    };

    // Eigenvector matrix: z[i] is the i-th column (eigenvector i).
    let mut z: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut col = vec![0.0f64; n];
            col[i] = 1.0;
            col
        })
        .collect();

    // NR tqli: iterate over each eigenvalue `l` from 0 to n-1.
    for l in 0..n {
        let mut iter_count = 0usize;
        loop {
            // Look for a single small sub-diagonal element e[m] within [l, n-1).
            // m will be the index where the block ends.
            let m = {
                let mut mm = l;
                while mm < n - 1 {
                    // |e[mm]| negligible compared to sum of adjacent diagonal elements.
                    let dd = d[mm].abs() + d[mm + 1].abs();
                    if e[mm].abs() + dd == dd {
                        break;
                    }
                    mm += 1;
                }
                mm
            };

            if m == l {
                break;
            } // e[l] is already negligible → d[l] is converged

            iter_count += 1;
            if iter_count > 30 {
                break;
            } // safeguard (should never trigger)

            // Form shift from the 2×2 bottom of the active block [l, m].
            // NR formula: g = (d[l+1]-d[l])/(2*e[l])
            //             r = hypot(g, 1)
            //             shift = d[m] - d[l] + e[l]/(g + sign(r, g))
            let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = g.hypot(1.0);
            let shift = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });

            // QL step: chase the bulge from index m-1 down to l.
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;

            // `g` gets reused in the sweep (rebind).
            let mut g_sweep = shift;

            // Inner loop sweeps from i = m-1 down to i = l (inclusive).
            let mut i = m;
            loop {
                if i == 0 {
                    break;
                }
                i -= 1; // i goes m-1, m-2, ..., l

                let f = s * e[i];
                let b = c * e[i];
                let r2 = f.hypot(g_sweep);
                e[i + 1] = r2;
                if r2.abs() < f64::EPSILON {
                    // Negligible rotation: deflate and restart the outer loop
                    // (NR tqli breaks out of the inner sweep here).
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r2;
                c = g_sweep / r2;
                g_sweep = d[i + 1] - p;
                let r3 = (d[i] - g_sweep) * s + 2.0 * c * b;
                p = s * r3;
                d[i + 1] = g_sweep + p;
                g_sweep = c * r3 - b;

                // Accumulate rotation into eigenvector columns i and i+1
                // (NR tqli: z[k][i+1] = s·z[k][i] + c·f;  z[k][i] = c·z[k][i] − s·f).
                let (left, right) = z.split_at_mut(i + 1);
                let col_i = &mut left[i];
                let col_ip1 = &mut right[0];
                for (zi, zip1) in col_i.iter_mut().zip(col_ip1.iter_mut()) {
                    let t0 = *zi;
                    let t1 = *zip1;
                    *zip1 = s * t0 + c * t1;
                    *zi = c * t0 - s * t1;
                }

                if i == l {
                    break;
                }
            }

            d[l] -= p;
            e[l] = g_sweep;
            e[m] = 0.0;
        }
    }

    // Sort eigenvalues ascending; apply same permutation to eigenvectors.
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap());

    let evals: Vec<f64> = idx.iter().map(|&i| d[i]).collect();
    let evecs: Vec<Vec<f64>> = idx.iter().map(|&i| z[i].clone()).collect();
    (evals, evecs)
}

// ---------------------------------------------------------------------------
// Lanczos with full re-orthogonalization
// ---------------------------------------------------------------------------

/// Find the `n_eigs` lowest eigenvalue-eigenvector pairs of a Hermitian
/// operator defined by its matrix-vector product `matvec`.
///
/// # Parameters
/// - `matvec`   – closure implementing `H|v⟩`
/// - `dim`      – dimension of the Hilbert space
/// - `n_eigs`   – number of lowest eigenpairs to return
/// - `max_iter` – maximum Krylov-space dimension (≤ dim)
/// - `tol`      – convergence tolerance ‖H|x⟩ − λ|x⟩‖₂
pub fn lanczos_eig<F>(
    matvec: F,
    dim: usize,
    n_eigs: usize,
    max_iter: usize,
    tol: f64,
) -> Result<EighResult>
where
    F: Fn(&Array1<C64>) -> Array1<C64>,
{
    if dim == 0 {
        return Err(QuantaError::InvalidState("lanczos_eig: dim = 0".into()));
    }
    if n_eigs == 0 {
        return Err(QuantaError::InvalidState("lanczos_eig: n_eigs = 0".into()));
    }
    let max_dim = max_iter.min(dim);

    // ----- Initialise random unit starting vector (deterministic xorshift64) -----
    let mut rng_state: u64 = 0xdeadbeef_cafebabe;
    let mut rand_f64 = || -> f64 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        (rng_state as i64) as f64 / i64::MAX as f64
    };

    let mut v0: Array1<C64> = Array1::from_iter((0..dim).map(|_| C64::new(rand_f64(), rand_f64())));
    let norm0 = v0.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    v0.mapv_inplace(|z| z / norm0);

    // Krylov basis.
    let mut basis: Vec<Array1<C64>> = Vec::with_capacity(max_dim);
    basis.push(v0);

    let mut alphas: Vec<f64> = Vec::with_capacity(max_dim);
    let mut betas: Vec<f64> = Vec::with_capacity(max_dim);

    // Inner product ⟨u|v⟩ = Σ conj(u_i) v_i
    let inner = |u: &Array1<C64>, v: &Array1<C64>| -> C64 {
        u.iter().zip(v.iter()).map(|(a, b)| a.conj() * b).sum()
    };

    let mut m = 0usize; // current Krylov dimension

    let result: Result<EighResult> = loop {
        // ---- Lanczos step m ----
        let vj = basis[m].clone();
        let mut w = matvec(&vj);

        // alpha_j = Re(⟨v_j | w⟩)
        let alpha_j = inner(&vj, &w).re;
        alphas.push(alpha_j);

        // w ← w - alpha_j * v_j
        w.zip_mut_with(&vj, |wi, vi| *wi -= alpha_j * vi);

        // w ← w - beta_{j-1} * v_{j-1}
        if m > 0 {
            let beta_prev = betas[m - 1];
            let vj_prev = basis[m - 1].clone();
            w.zip_mut_with(&vj_prev, |wi, vi| *wi -= beta_prev * vi);
        }

        // Full re-orthogonalisation (twice for numerical stability — Daniel et al.).
        for _ in 0..2 {
            for vk in &basis {
                let dot = inner(vk, &w);
                w.zip_mut_with(vk, |wi, vki| *wi -= dot * vki);
            }
        }

        let beta_j = w.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        m += 1; // Krylov space now has dimension m

        // Check for invariant subspace.
        let invariant = beta_j < 1e-14;
        if !invariant && m < max_dim {
            betas.push(beta_j);
            let new_v = w.mapv(|z| z / beta_j);
            basis.push(new_v);
        }

        // ---- Diagonalise the tridiagonal T of size m×m ----
        let (t_evals, t_evecs) = tridiag_eig(&alphas[..m], &betas[..m.saturating_sub(1)]);

        // Select the n_eigs lowest Ritz pairs.
        let k = n_eigs.min(m);

        // Reconstruct Ritz vectors: x_i = V * y_i
        let mut ritz_vecs: Vec<Array1<C64>> = Vec::with_capacity(k);
        for y in t_evecs.iter().take(k) {
            let mut x = Array1::zeros(dim);
            for (j, vb) in basis[..m].iter().enumerate() {
                let coeff = C64::new(y[j], 0.0);
                x.zip_mut_with(vb, |xi, vji| *xi += coeff * vji);
            }
            ritz_vecs.push(x);
        }

        // ---- Convergence check ----
        let mut all_converged = true;
        for i in 0..k {
            let lam = t_evals[i];
            let x = &ritz_vecs[i];
            let hx = matvec(x);
            let residual = hx
                .iter()
                .zip(x.iter())
                .map(|(hi, xi)| (hi - lam * xi).norm_sqr())
                .sum::<f64>()
                .sqrt();
            if residual > tol {
                all_converged = false;
                break;
            }
        }

        if all_converged || invariant || m >= max_dim {
            let eigenvalues = Array1::from_iter(t_evals[..k].iter().cloned());
            let mut eigenvectors = Array2::zeros((dim, k));
            for (i, rv) in ritz_vecs.into_iter().enumerate() {
                eigenvectors.column_mut(i).assign(&rv);
            }
            break Ok(EighResult {
                eigenvalues,
                eigenvectors,
            });
        }
    };

    result
}

// ---------------------------------------------------------------------------
// Krylov propagator: w = exp(c·H) v
// ---------------------------------------------------------------------------

/// Compute `exp(c·H)·v` for a Hermitian operator H given by `matvec`, using a
/// Lanczos Krylov subspace.
///
/// # Mathematical description
///
/// Builds an m-dimensional Krylov space K_m = span{v, Hv, …, H^{m−1}v} with an
/// orthonormal Lanczos basis V_m, so that V_m† H V_m = T_m (real symmetric
/// tridiagonal). The propagated vector is approximated as
///
///   exp(c·H) v ≈ ‖v‖ · V_m · exp(c·T_m) · e₁
///
/// where exp(c·T_m) is computed exactly from the spectral decomposition of T_m.
/// With c = −i·dt this is the real-time propagator, with c = −dt the
/// imaginary-time projector.
///
/// # Complexity
///
/// O(m · cost(matvec) + m²·dim) for the basis (full re-orthogonalisation),
/// plus O(m³) per convergence check for the tridiagonal eigendecomposition.
///
/// # Convergence
///
/// The basis is grown until two successive approximations differ by less than
/// `tol·‖v‖` (or an invariant subspace is found, which makes the result exact).
/// Typical m for ‖c·H‖ ≲ 1 is 10–30.
///
/// # References
///
/// - T. J. Park, J. C. Light, J. Chem. Phys. 85, 5870 (1986).
/// - M. Hochbruck, C. Lubich, SIAM J. Numer. Anal. 34, 1911 (1997).
pub fn krylov_expv<F>(
    matvec: F,
    v: &Array1<C64>,
    c: C64,
    max_krylov: usize,
    tol: f64,
) -> Result<Array1<C64>>
where
    F: Fn(&Array1<C64>) -> Array1<C64>,
{
    let dim = v.len();
    if dim == 0 {
        return Err(QuantaError::InvalidState("krylov_expv: dim = 0".into()));
    }

    let norm0 = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    if norm0 == 0.0 {
        return Ok(Array1::zeros(dim));
    }

    let max_dim = max_krylov.clamp(1, dim);

    let inner = |u: &Array1<C64>, w: &Array1<C64>| -> C64 {
        u.iter().zip(w.iter()).map(|(a, b)| a.conj() * b).sum()
    };

    let mut basis: Vec<Array1<C64>> = Vec::with_capacity(max_dim);
    basis.push(v.mapv(|z| z / norm0));

    let mut alphas: Vec<f64> = Vec::with_capacity(max_dim);
    let mut betas: Vec<f64> = Vec::with_capacity(max_dim);

    // Approximation from the current m-dimensional Krylov space:
    // w = ‖v‖ · V_m · exp(c·T_m) · e₁.
    let approx = |alphas: &[f64], betas: &[f64], basis: &[Array1<C64>]| -> Array1<C64> {
        let m = alphas.len();
        let (evals, evecs) = tridiag_eig(alphas, &betas[..m - 1]);
        // coeff_j = Σ_i y_i[j] · exp(c·λ_i) · y_i[0]
        let mut out = Array1::<C64>::zeros(dim);
        for (j, vb) in basis[..m].iter().enumerate() {
            let mut coeff = C64::new(0.0, 0.0);
            for (lam, y) in evals.iter().zip(evecs.iter()) {
                coeff += (c * lam).exp() * (y[j] * y[0]);
            }
            coeff *= norm0;
            out.zip_mut_with(vb, |oi, vi| *oi += coeff * vi);
        }
        out
    };

    let mut prev: Option<Array1<C64>> = None;
    let mut m = 0usize;

    loop {
        // Lanczos step (identical recurrence to lanczos_eig).
        let vj = basis[m].clone();
        let mut w = matvec(&vj);

        let alpha_j = inner(&vj, &w).re;
        alphas.push(alpha_j);
        w.zip_mut_with(&vj, |wi, vi| *wi -= alpha_j * vi);
        if m > 0 {
            let beta_prev = betas[m - 1];
            let vj_prev = basis[m - 1].clone();
            w.zip_mut_with(&vj_prev, |wi, vi| *wi -= beta_prev * vi);
        }
        for _ in 0..2 {
            for vk in &basis {
                let dot = inner(vk, &w);
                w.zip_mut_with(vk, |wi, vki| *wi -= dot * vki);
            }
        }
        let beta_j = w.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        m += 1;

        let invariant = beta_j < 1e-14;
        let cur = approx(&alphas, &betas, &basis);

        if invariant || m >= max_dim {
            return Ok(cur);
        }

        if let Some(p) = &prev {
            let diff: f64 = cur
                .iter()
                .zip(p.iter())
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                .sqrt();
            if diff <= tol * norm0 {
                return Ok(cur);
            }
        }
        prev = Some(cur);

        betas.push(beta_j);
        basis.push(w.mapv(|z| z / beta_j));
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn diag_matvec(diag: &[f64], v: &Array1<C64>) -> Array1<C64> {
        Array1::from_iter(diag.iter().zip(v.iter()).map(|(d, z)| d * z))
    }

    #[test]
    fn test_lanczos_diagonal() {
        let diag = vec![5.0, 1.0, 3.0, 2.0, 4.0];
        let dim = diag.len();
        let d = diag.clone();
        let res = lanczos_eig(move |v| diag_matvec(&d, v), dim, 2, dim, 1e-10).unwrap();

        assert_abs_diff_eq!(res.eigenvalues[0], 1.0, epsilon = 1e-8);
        assert_abs_diff_eq!(res.eigenvalues[1], 2.0, epsilon = 1e-8);
    }

    #[test]
    fn test_tridiag_eig_small() {
        // 3×3 tridiagonal: diag=[2,3,4], off=[1,1]
        // Matrix = [[2,1,0],[1,3,1],[0,1,4]]
        // Char poly: l³ - 9l² + 24l - 18 = 0
        let (evals, _) = tridiag_eig(&[2.0, 3.0, 4.0], &[1.0, 1.0]);
        eprintln!("tridiag_eig evals = {:?}", evals);
        assert_eq!(evals.len(), 3);
        assert!(evals[0] < evals[1], "evals not ascending: {:?}", evals);
        assert!(evals[1] < evals[2], "evals not ascending: {:?}", evals);

        // Check det(A - λI) ≈ 0 for each computed eigenvalue.
        for &lam in &evals {
            let det = (2.0 - lam) * ((3.0 - lam) * (4.0 - lam) - 1.0) - (4.0 - lam);
            assert_abs_diff_eq!(det, 0.0, epsilon = 1e-8);
        }
    }

    #[test]
    fn test_tridiag_eig_eigenvectors() {
        // T = [[2,1,0],[1,3,1],[0,1,4]]: check T·y = λ·y for every pair.
        let alpha = [2.0, 3.0, 4.0];
        let beta = [1.0, 1.0];
        let (evals, evecs) = tridiag_eig(&alpha, &beta);
        for i in 0..3 {
            let y = &evecs[i];
            for r in 0..3 {
                let mut ty = alpha[r] * y[r];
                if r > 0 {
                    ty += beta[r - 1] * y[r - 1];
                }
                if r < 2 {
                    ty += beta[r] * y[r + 1];
                }
                assert_abs_diff_eq!(ty, evals[i] * y[r], epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn test_tridiag_eig_1x1() {
        let (evals, evecs) = tridiag_eig(&[7.5], &[]);
        assert_eq!(evals.len(), 1);
        assert_abs_diff_eq!(evals[0], 7.5, epsilon = 1e-15);
        assert_abs_diff_eq!(evecs[0][0], 1.0, epsilon = 1e-15);
    }

    #[test]
    fn test_krylov_expv_matches_dense() {
        // exp(−0.7i·H)·v for a 6×6 Hermitian H, validated against the dense
        // spectral decomposition.
        let n = 6;
        let mut h = Array2::<C64>::zeros((n, n));
        for i in 0..n {
            h[(i, i)] = C64::new(i as f64 * 0.3 - 1.0, 0.0);
            for j in (i + 1)..n {
                let v = C64::new(0.1 * (i + j) as f64, 0.05 * (i as f64 - j as f64));
                h[(i, j)] = v;
                h[(j, i)] = v.conj();
            }
        }
        let matvec = |v: &Array1<C64>| -> Array1<C64> {
            let mut out = Array1::zeros(n);
            for r in 0..n {
                for c in 0..n {
                    out[r] += h[(r, c)] * v[c];
                }
            }
            out
        };

        let mut v0 = Array1::<C64>::zeros(n);
        v0[0] = C64::new(1.0, 0.0);
        v0[3] = C64::new(0.5, -0.2);

        let c = C64::new(0.0, -0.7);
        let kry = krylov_expv(matvec, &v0, c, 30, 1e-12).unwrap();

        // Dense reference: V·exp(c·λ)·V†·v0.
        let eig = crate::dense::eigh(&h).unwrap();
        let vmat = &eig.eigenvectors;
        let mut reference = Array1::<C64>::zeros(n);
        for k in 0..n {
            let mut proj = C64::new(0.0, 0.0);
            for r in 0..n {
                proj += vmat[(r, k)].conj() * v0[r];
            }
            let phase = (c * eig.eigenvalues[k]).exp();
            for r in 0..n {
                reference[r] += vmat[(r, k)] * phase * proj;
            }
        }

        for (a, b) in kry.iter().zip(reference.iter()) {
            assert!((a - b).norm() < 1e-8, "krylov {} vs dense {}", a, b);
        }
    }

    #[test]
    fn test_lanczos_single_step() {
        // 1-dimensional: matvec just scales by 3.
        let res = lanczos_eig(|v| v.mapv(|z| 3.0 * z), 1, 1, 1, 1e-12).unwrap();
        assert_abs_diff_eq!(res.eigenvalues[0], 3.0, epsilon = 1e-10);
    }
}
