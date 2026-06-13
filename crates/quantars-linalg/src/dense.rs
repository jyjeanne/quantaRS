//! CPU-based linear algebra using a pure-Rust Jacobi SVD / eigendecomposition.

use ndarray::{Array1, Array2};
use num_complex::Complex;

use crate::{
    C64, QuantaError, Result,
    backend::{EighResult, LinalgBackend, SvdResult},
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Frobenius norm of a matrix.
fn frobenius(m: &Array2<C64>) -> f64 {
    m.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// Matrix multiply A (m×k) * B (k×n) → (m×n). Test-only helper.
#[cfg(test)]
fn matmul(a: &Array2<C64>, b: &Array2<C64>) -> Array2<C64> {
    let (m, k) = a.dim();
    let (k2, n) = b.dim();
    assert_eq!(k, k2, "matmul dimension mismatch");
    let mut out = Array2::zeros((m, n));
    for i in 0..m {
        for j in 0..n {
            let mut s = C64::new(0.0, 0.0);
            for l in 0..k {
                s += a[(i, l)] * b[(l, j)];
            }
            out[(i, j)] = s;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Complex Hermitian Jacobi eigendecomposition
// ---------------------------------------------------------------------------

/// Diagonalise the n×n complex Hermitian matrix `h` using the Jacobi sweep
/// algorithm.  Returns (eigenvalues, eigenvectors) where eigenvectors are
/// the *columns* of the returned matrix (same convention as numpy.linalg.eigh).
///
/// # Algorithm
/// - Maintain the current matrix M (starts as a copy of h) and a unitary
///   accumulator V (starts as identity).
/// - Each sweep iterates over all off-diagonal pairs (p, q) with p < q.
///   If |M[p,q]| > tol we apply a complex Jacobi rotation G that zeros it.
/// - The rotation is defined by:
///   - phi = arg(M[p,q])                         ← phase of the off-diagonal
///   - |M[p,q]| = r
///   - gamma = (M[q,q].re - M[p,p].re) / (2*r)
///   - t (real) = sign(gamma) / (|gamma| + sqrt(1 + gamma²))
///   - c = 1/sqrt(1+t²),  s_complex = t*c * exp(-i*phi)
///
///   so that after the rotation the (p,q) element vanishes.
pub(crate) fn jacobi_eigh(h: &Array2<C64>) -> Result<(Array1<f64>, Array2<C64>)> {
    let n = h.nrows();
    if h.ncols() != n {
        return Err(QuantaError::DimensionMessage(
            "jacobi_eigh: matrix must be square".into(),
        ));
    }

    // Working copy (stays Hermitian throughout)
    let mut m: Array2<C64> = h.to_owned();
    // Rotation accumulator (becomes the eigenvector matrix)
    let mut v: Array2<C64> = Array2::eye(n);

    let frob = frobenius(h);
    // If the matrix is zero, return immediately.
    if frob == 0.0 {
        return Ok((Array1::zeros(n), v));
    }
    let tol = 1e-14 * frob / (n as f64);
    let max_sweeps = 100 * n;

    'outer: for _ in 0..max_sweeps {
        // Find the largest |off-diagonal| element.
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let r = m[(p, q)].norm();
                if r > max_off {
                    max_off = r;
                }
            }
        }
        if max_off <= tol {
            break 'outer;
        }

        // One Jacobi sweep over all (p,q) pairs.
        for p in 0..n {
            for q in (p + 1)..n {
                let r = m[(p, q)].norm();
                if r <= tol {
                    continue;
                }

                // Phase of the off-diagonal element.
                let phi = m[(p, q)].arg();

                // Angle parameters (real arithmetic).
                let gamma = (m[(q, q)].re - m[(p, p)].re) / (2.0 * r);
                let t = {
                    let abs_g = gamma.abs();
                    let sign_g = if gamma >= 0.0 { 1.0_f64 } else { -1.0_f64 };
                    sign_g / (abs_g + (1.0 + gamma * gamma).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                // s_complex = t*c * e^{-i*phi}
                let sc = Complex::from_polar(t * c, -phi);

                // Apply the similarity transform: M ← G† M G,  accumulate V ← V G
                //
                // Rotation G at the (p,q) 2×2 block:
                //   G[p,p] = c,           G[p,q] = conj(sc)
                //   G[q,p] = -sc,         G[q,q] = c
                //
                // G† at the (p,q) block:
                //   G†[p,p] = c,          G†[p,q] = -conj(sc)   (= conj(G[q,p]))
                //   G†[q,p] = sc,         G†[q,q] = c            (= conj(G[p,q]) then negate... wait)
                //
                // More carefully: G†[i,j] = conj(G[j,i])
                //   G†[p,p] = conj(G[p,p]) = c
                //   G†[p,q] = conj(G[q,p]) = conj(-sc) = -conj(sc)
                //   G†[q,p] = conj(G[p,q]) = conj(conj(sc)) = sc
                //   G†[q,q] = conj(G[q,q]) = c
                //
                // Step 1: B = M * G  (right-multiply; updates columns p and q)
                //   B[i,p] = M[i,p]*G[p,p] + M[i,q]*G[q,p] = c*M[i,p] - sc*M[i,q]
                //   B[i,q] = M[i,p]*G[p,q] + M[i,q]*G[q,q] = conj(sc)*M[i,p] + c*M[i,q]
                for i in 0..n {
                    let mip = m[(i, p)];
                    let miq = m[(i, q)];
                    m[(i, p)] = c * mip - sc * miq;
                    m[(i, q)] = sc.conj() * mip + c * miq;
                }
                // Step 2: M' = G† * B  (left-multiply; updates rows p and q)
                //   M'[p,j] = G†[p,p]*B[p,j] + G†[p,q]*B[q,j] = c*B[p,j] - conj(sc)*B[q,j]
                //   M'[q,j] = G†[q,p]*B[p,j] + G†[q,q]*B[q,j] = sc*B[p,j] + c*B[q,j]
                for j in 0..n {
                    let bpj = m[(p, j)];
                    let bqj = m[(q, j)];
                    m[(p, j)] = c * bpj - sc.conj() * bqj;
                    m[(q, j)] = sc * bpj + c * bqj;
                }
                // Force exact Hermitian symmetry and zero out the (p,q) pair.
                m[(p, q)] = C64::new(0.0, 0.0);
                m[(q, p)] = C64::new(0.0, 0.0);

                // Accumulate rotation into V: V' = V * G  (same as step 1)
                //   V'[i,p] = V[i,p]*G[p,p] + V[i,q]*G[q,p] = c*V[i,p] - sc*V[i,q]
                //   V'[i,q] = V[i,p]*G[p,q] + V[i,q]*G[q,q] = conj(sc)*V[i,p] + c*V[i,q]
                for i in 0..n {
                    let vip = v[(i, p)];
                    let viq = v[(i, q)];
                    v[(i, p)] = c * vip - sc * viq;
                    v[(i, q)] = sc.conj() * vip + c * viq;
                }
            }
        }
    }

    // Extract diagonal as eigenvalues.
    let eigenvalues: Array1<f64> = Array1::from_iter((0..n).map(|i| m[(i, i)].re));

    Ok((eigenvalues, v))
}

// ---------------------------------------------------------------------------
// Sort eigenvalues (and corresponding eigenvectors) in ascending order.
// ---------------------------------------------------------------------------
fn sort_eigh_ascending(
    eigenvalues: Array1<f64>,
    eigenvectors: Array2<C64>,
) -> (Array1<f64>, Array2<C64>) {
    let n = eigenvalues.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| eigenvalues[a].partial_cmp(&eigenvalues[b]).unwrap());

    let sorted_vals: Array1<f64> = Array1::from_iter(idx.iter().map(|&i| eigenvalues[i]));
    let sorted_vecs: Array2<C64> = {
        let cols: Vec<_> = idx
            .iter()
            .map(|&i| eigenvectors.column(i).to_owned())
            .collect();
        let n_rows = eigenvectors.nrows();
        let mut out = Array2::zeros((n_rows, n));
        for (j, col) in cols.into_iter().enumerate() {
            out.column_mut(j).assign(&col);
        }
        out
    };
    (sorted_vals, sorted_vecs)
}

// ---------------------------------------------------------------------------
// CpuBackend
// ---------------------------------------------------------------------------

/// Pure-Rust CPU linear-algebra back-end.
pub struct CpuBackend;

impl LinalgBackend for CpuBackend {
    /// Full SVD via one-sided Jacobi rotations applied to the columns of A.
    ///
    /// One-sided Jacobi computes small singular values to high *relative*
    /// accuracy (unlike the A†A eigendecomposition approach, which loses
    /// everything below √ε·σ_max), and the returned U is orthonormal by
    /// construction. The result is rank-revealing: singular values below
    /// `σ_max · 1e-14` are dropped, so the returned rank k may be smaller
    /// than min(m, n). At least one triplet is always returned.
    fn svd(&self, a: &Array2<C64>) -> Result<SvdResult> {
        let (m, n) = a.dim();
        if m == 0 || n == 0 {
            return Err(QuantaError::DimensionMessage(
                "svd: matrix must be non-empty".into(),
            ));
        }

        // W starts as A; its columns converge to s_j · u_j.
        let mut w = a.to_owned();
        // V accumulates the right singular vectors (columns).
        let mut v: Array2<C64> = Array2::eye(n);

        let tol = 1e-14_f64;
        let max_sweeps = 100;

        for _ in 0..max_sweeps {
            let mut changed = false;
            for p in 0..n {
                for q in (p + 1)..n {
                    // Gram elements of columns p and q.
                    let mut app = 0.0_f64;
                    let mut aqq = 0.0_f64;
                    let mut apq = C64::new(0.0, 0.0);
                    for i in 0..m {
                        app += w[(i, p)].norm_sqr();
                        aqq += w[(i, q)].norm_sqr();
                        apq += w[(i, p)].conj() * w[(i, q)];
                    }
                    let r = apq.norm();
                    if r <= tol * (app * aqq).sqrt() {
                        continue;
                    }
                    changed = true;

                    // Same 2×2 Hermitian rotation as jacobi_eigh, applied to
                    // the Gram matrix [[app, apq], [conj(apq), aqq]].
                    let phi = apq.arg();
                    let gamma = (aqq - app) / (2.0 * r);
                    let t = {
                        let sign_g = if gamma >= 0.0 { 1.0_f64 } else { -1.0_f64 };
                        sign_g / (gamma.abs() + (1.0 + gamma * gamma).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let sc = Complex::from_polar(t * c, -phi);

                    // Rotate columns p, q of W and V.
                    for i in 0..m {
                        let wip = w[(i, p)];
                        let wiq = w[(i, q)];
                        w[(i, p)] = c * wip - sc * wiq;
                        w[(i, q)] = sc.conj() * wip + c * wiq;
                    }
                    for i in 0..n {
                        let vip = v[(i, p)];
                        let viq = v[(i, q)];
                        v[(i, p)] = c * vip - sc * viq;
                        v[(i, q)] = sc.conj() * vip + c * viq;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Singular values are the column norms of W; sort descending.
        let mut order: Vec<(f64, usize)> = (0..n)
            .map(|j| {
                let nrm = (0..m).map(|i| w[(i, j)].norm_sqr()).sum::<f64>().sqrt();
                (nrm, j)
            })
            .collect();
        order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

        // Rank-revealing cut: drop noise-level triplets, keep at least one.
        let s_max = order[0].0;
        let rank_tol = s_max * 1e-14;
        let k_max = m.min(n);
        let k = order
            .iter()
            .take(k_max)
            .take_while(|&&(s, _)| s > rank_tol)
            .count()
            .max(1);

        let mut u_mat = Array2::<C64>::zeros((m, k));
        let mut s_vals = Array1::<f64>::zeros(k);
        let mut vh_mat = Array2::<C64>::zeros((k, n));
        for (out_j, &(s, j)) in order.iter().take(k).enumerate() {
            s_vals[out_j] = s;
            if s > 0.0 {
                let inv = C64::new(1.0 / s, 0.0);
                for i in 0..m {
                    u_mat[(i, out_j)] = w[(i, j)] * inv;
                }
            }
            for i in 0..n {
                vh_mat[(out_j, i)] = v[(i, j)].conj();
            }
        }

        Ok(SvdResult {
            u: u_mat,
            s: s_vals,
            vh: vh_mat,
        })
    }

    /// Truncated SVD: run full SVD then keep only `max_singular_values` triplets.
    fn truncated_svd(&self, a: &Array2<C64>, max_singular_values: usize) -> Result<SvdResult> {
        let full = self.svd(a)?;
        let k = max_singular_values.min(full.s.len());

        let s = full.s.slice(ndarray::s![..k]).to_owned();
        let u = full.u.slice(ndarray::s![.., ..k]).to_owned();
        let vh = full.vh.slice(ndarray::s![..k, ..]).to_owned();

        Ok(SvdResult { u, s, vh })
    }

    /// Hermitian eigendecomposition (ascending eigenvalue order).
    fn eigh(&self, a: &Array2<C64>) -> Result<EighResult> {
        let n = a.nrows();
        if a.ncols() != n {
            return Err(QuantaError::DimensionMessage(
                "eigh: matrix must be square".into(),
            ));
        }
        let (raw_vals, raw_vecs) = jacobi_eigh(a)?;
        let (eigenvalues, eigenvectors) = sort_eigh_ascending(raw_vals, raw_vecs);
        Ok(EighResult {
            eigenvalues,
            eigenvectors,
        })
    }
}

// ---------------------------------------------------------------------------
// Free functions
// ---------------------------------------------------------------------------

/// Full SVD of `a`.  Equivalent to `CpuBackend.svd(a)`.
pub fn svd(a: &Array2<C64>) -> Result<SvdResult> {
    CpuBackend.svd(a)
}

/// Truncated SVD: keep at most `chi` leading singular triplets.
pub fn truncated_svd(a: &Array2<C64>, chi: usize) -> Result<SvdResult> {
    CpuBackend.truncated_svd(a, chi)
}

/// Full SVD (alias for `svd`).
pub fn svd_full(a: &Array2<C64>) -> Result<SvdResult> {
    CpuBackend.svd(a)
}

/// Hermitian eigendecomposition (ascending eigenvalue order).
pub fn eigh(a: &Array2<C64>) -> Result<EighResult> {
    CpuBackend.eigh(a)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{Axis, array};

    fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    /// Build a random Hermitian n×n matrix for testing.
    fn random_hermitian(n: usize) -> Array2<C64> {
        let mut h = Array2::zeros((n, n));
        for i in 0..n {
            h[(i, i)] = c((i as f64 + 1.0) * 2.0, 0.0);
            for j in (i + 1)..n {
                let v = c((i + j) as f64 * 0.1, (i as f64 - j as f64) * 0.05);
                h[(i, j)] = v;
                h[(j, i)] = v.conj();
            }
        }
        h
    }

    #[test]
    fn test_svd_reconstruction() {
        // Small 3×2 matrix.
        let a: Array2<C64> = array![
            [c(1.0, 0.0), c(2.0, 0.0)],
            [c(3.0, 0.0), c(4.0, 0.0)],
            [c(5.0, 0.0), c(6.0, 0.0)]
        ];
        let res = svd(&a).unwrap();
        // Reconstruct: U * diag(s) * Vh
        let k = res.s.len();
        let mut recon: Array2<C64> = Array2::zeros((a.nrows(), a.ncols()));
        for i in 0..k {
            let u_col = res.u.column(i);
            let vh_row = res.vh.row(i);
            for r in 0..a.nrows() {
                for c_idx in 0..a.ncols() {
                    recon[(r, c_idx)] += res.s[i] * u_col[r] * vh_row[c_idx];
                }
            }
        }
        for r in 0..a.nrows() {
            for col in 0..a.ncols() {
                assert_abs_diff_eq!(recon[(r, col)].re, a[(r, col)].re, epsilon = 1e-8);
                assert_abs_diff_eq!(recon[(r, col)].im, a[(r, col)].im, epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_eigh_hermitian() {
        let h = random_hermitian(4);
        let res = eigh(&h).unwrap();
        // Eigenvalues ascending.
        for i in 1..res.eigenvalues.len() {
            assert!(res.eigenvalues[i] >= res.eigenvalues[i - 1] - 1e-10);
        }
        // A * v = λ * v for each eigenpair.
        for i in 0..res.eigenvalues.len() {
            let lam = res.eigenvalues[i];
            let v = res.eigenvectors.column(i).to_owned();
            let av = matmul(&h, &v.clone().insert_axis(Axis(1)));
            let lv = v.mapv(|z| z * lam);
            for r in 0..av.nrows() {
                assert_abs_diff_eq!(av[(r, 0)].re, lv[r].re, epsilon = 1e-8);
                assert_abs_diff_eq!(av[(r, 0)].im, lv[r].im, epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_truncated_svd() {
        let a: Array2<C64> = array![
            [c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0)],
            [c(4.0, 0.0), c(5.0, 0.0), c(6.0, 0.0)]
        ];
        let res = truncated_svd(&a, 2).unwrap();
        assert_eq!(res.s.len(), 2);
        assert!(res.s[0] >= res.s[1]);
    }
}
