use crate::C64;
use ndarray::{Array1, Array2};

/// Result of a Singular Value Decomposition A = U * diag(s) * Vh
pub struct SvdResult {
    /// m×k left singular vectors (columns)
    pub u: Array2<C64>,
    /// k singular values in descending order
    pub s: Array1<f64>,
    /// k×n right singular vectors, conjugate-transposed (rows)
    pub vh: Array2<C64>,
}

/// Result of a Hermitian eigendecomposition A = V * diag(λ) * V†
pub struct EighResult {
    /// Eigenvalues in ascending order
    pub eigenvalues: Array1<f64>,
    /// Columns are the corresponding eigenvectors
    pub eigenvectors: Array2<C64>,
}

/// Abstraction over linear-algebra back-ends (CPU, GPU, …)
pub trait LinalgBackend {
    /// Full SVD of `a` (m×n).  Returns min(m,n) singular values.
    fn svd(&self, a: &Array2<C64>) -> crate::Result<SvdResult>;

    /// Truncated SVD: keep at most `max_singular_values` leading singular triplets.
    fn truncated_svd(
        &self,
        a: &Array2<C64>,
        max_singular_values: usize,
    ) -> crate::Result<SvdResult>;

    /// Hermitian eigendecomposition of a square Hermitian matrix.
    fn eigh(&self, a: &Array2<C64>) -> crate::Result<EighResult>;

    /// Matrix product C = A·B. The default is a naive CPU implementation;
    /// accelerated back-ends (GPU, BLAS) override this.
    fn matmul(&self, a: &Array2<C64>, b: &Array2<C64>) -> crate::Result<Array2<C64>> {
        let (m, k) = a.dim();
        let (k2, n) = b.dim();
        if k != k2 {
            return Err(crate::QuantaError::DimensionMessage(format!(
                "matmul: inner dimensions differ: {} vs {}",
                k, k2
            )));
        }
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
        Ok(out)
    }
}
