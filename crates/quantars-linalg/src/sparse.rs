//! Compressed Sparse Row (CSR) matrix for sparse quantum operators.

use crate::{C64, QuantaError, Result};
use ndarray::{Array1, Array2};

/// A sparse matrix stored in Compressed Sparse Row (CSR) format.
///
/// The three arrays satisfy:
/// - `row_ptr[i]..row_ptr[i+1]` is the range of entries in row `i`.
/// - `col_idx[k]` is the column index of the k-th stored element.
/// - `values[k]`  is the value of the k-th stored element.
pub struct SparseMatrix {
    pub nrows: usize,
    pub ncols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<C64>,
}

impl SparseMatrix {
    // -----------------------------------------------------------------------
    // Constructors
    // -----------------------------------------------------------------------

    /// Create an empty (all-zero) sparse matrix.
    pub fn new(nrows: usize, ncols: usize) -> Self {
        SparseMatrix {
            nrows,
            ncols,
            row_ptr: vec![0usize; nrows + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Build a CSR matrix from coordinate (COO) triplets.
    ///
    /// Duplicate `(row, col)` entries are *summed*.  The triplets need not be
    /// sorted; the constructor sorts them by (row, col) internally.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[C64],
    ) -> Self {
        assert_eq!(
            rows.len(),
            cols.len(),
            "rows and cols must have the same length"
        );
        assert_eq!(
            rows.len(),
            vals.len(),
            "rows and vals must have the same length"
        );

        // Collect, validate, and sort triplets by (row, col).
        let mut triplets: Vec<(usize, usize, C64)> = rows
            .iter()
            .zip(cols.iter())
            .zip(vals.iter())
            .map(|((&r, &c), &v)| {
                assert!(r < nrows, "row index {r} out of bounds for nrows={nrows}");
                assert!(c < ncols, "col index {c} out of bounds for ncols={ncols}");
                (r, c, v)
            })
            .collect();

        triplets.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

        // Merge duplicates.
        let mut merged: Vec<(usize, usize, C64)> = Vec::with_capacity(triplets.len());
        for (r, c, v) in triplets {
            if let Some(last) = merged.last_mut()
                && last.0 == r
                && last.1 == c
            {
                last.2 += v;
                continue;
            }
            merged.push((r, c, v));
        }

        // Build CSR arrays.
        let nnz = merged.len();
        let mut row_ptr = vec![0usize; nrows + 1];
        let mut col_idx = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);

        for (r, c, v) in &merged {
            row_ptr[r + 1] += 1;
            col_idx.push(*c);
            values.push(*v);
        }
        // Prefix-sum to get CSR row_ptr.
        for i in 1..=nrows {
            row_ptr[i] += row_ptr[i - 1];
        }

        SparseMatrix {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Build a sparse matrix from a dense matrix, discarding entries with
    /// `|value| <= tol`.
    pub fn from_dense(dense: &Array2<C64>, tol: f64) -> Self {
        let (nrows, ncols) = dense.dim();
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for r in 0..nrows {
            for c in 0..ncols {
                let v = dense[(r, c)];
                if v.norm() > tol {
                    rows.push(r);
                    cols.push(c);
                    vals.push(v);
                }
            }
        }
        Self::from_triplets(nrows, ncols, &rows, &cols, &vals)
    }

    // -----------------------------------------------------------------------
    // Accessors
    // -----------------------------------------------------------------------

    /// Number of explicitly stored (non-zero) entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    // -----------------------------------------------------------------------
    // Dense conversion
    // -----------------------------------------------------------------------

    /// Convert to a dense `ndarray` matrix.
    pub fn to_dense(&self) -> Array2<C64> {
        let mut out = Array2::zeros((self.nrows, self.ncols));
        for r in 0..self.nrows {
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                out[(r, self.col_idx[k])] += self.values[k];
            }
        }
        out
    }

    // -----------------------------------------------------------------------
    // Matrix-vector product
    // -----------------------------------------------------------------------

    /// Sparse matrix-vector product: `y = self * v`.
    pub fn matvec(&self, v: &Array1<C64>) -> Array1<C64> {
        assert_eq!(
            v.len(),
            self.ncols,
            "matvec: vector length {} != ncols {}",
            v.len(),
            self.ncols
        );
        let mut y = Array1::zeros(self.nrows);
        for r in 0..self.nrows {
            let mut acc = C64::new(0.0, 0.0);
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc += self.values[k] * v[self.col_idx[k]];
            }
            y[r] = acc;
        }
        y
    }

    // -----------------------------------------------------------------------
    // Arithmetic
    // -----------------------------------------------------------------------

    /// Element-wise addition of two sparse matrices with the same shape.
    pub fn add(&self, other: &SparseMatrix) -> Result<SparseMatrix> {
        if self.nrows != other.nrows || self.ncols != other.ncols {
            return Err(QuantaError::DimensionMessage(format!(
                "SparseMatrix::add: shape ({},{}) != ({},{})",
                self.nrows, self.ncols, other.nrows, other.ncols
            )));
        }
        // Build new COO from both matrices and use from_triplets to handle
        // duplicate positions.
        let nnz_total = self.nnz() + other.nnz();
        let mut rows = Vec::with_capacity(nnz_total);
        let mut cols = Vec::with_capacity(nnz_total);
        let mut vals = Vec::with_capacity(nnz_total);

        for r in 0..self.nrows {
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                rows.push(r);
                cols.push(self.col_idx[k]);
                vals.push(self.values[k]);
            }
        }
        for r in 0..other.nrows {
            for k in other.row_ptr[r]..other.row_ptr[r + 1] {
                rows.push(r);
                cols.push(other.col_idx[k]);
                vals.push(other.values[k]);
            }
        }

        Ok(SparseMatrix::from_triplets(
            self.nrows, self.ncols, &rows, &cols, &vals,
        ))
    }

    /// Scalar multiplication: `s * self`.
    pub fn scale(&self, s: C64) -> SparseMatrix {
        SparseMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values: self.values.iter().map(|&v| s * v).collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    #[test]
    fn test_from_triplets_basic() {
        // 3×3 identity.
        let sp = SparseMatrix::from_triplets(
            3,
            3,
            &[0, 1, 2],
            &[0, 1, 2],
            &[c(1.0, 0.0), c(1.0, 0.0), c(1.0, 0.0)],
        );
        assert_eq!(sp.nnz(), 3);
        let d = sp.to_dense();
        for i in 0..3 {
            assert_abs_diff_eq!(d[(i, i)].re, 1.0, epsilon = 1e-15);
        }
        assert_abs_diff_eq!(d[(0, 1)].re, 0.0, epsilon = 1e-15);
    }

    #[test]
    fn test_from_triplets_duplicates() {
        // Two entries at (0,0) should be summed.
        let sp = SparseMatrix::from_triplets(
            2,
            2,
            &[0, 0, 1],
            &[0, 0, 1],
            &[c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0)],
        );
        assert_eq!(sp.nnz(), 2); // (0,0) merged, (1,1)
        let d = sp.to_dense();
        assert_abs_diff_eq!(d[(0, 0)].re, 3.0, epsilon = 1e-15);
        assert_abs_diff_eq!(d[(1, 1)].re, 3.0, epsilon = 1e-15);
    }

    #[test]
    fn test_matvec() {
        // 2×2 matrix [[1,2],[3,4]] * [1,1] = [3,7]
        let sp = SparseMatrix::from_triplets(
            2,
            2,
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0), c(4.0, 0.0)],
        );
        let v = Array1::from_vec(vec![c(1.0, 0.0), c(1.0, 0.0)]);
        let y = sp.matvec(&v);
        assert_abs_diff_eq!(y[0].re, 3.0, epsilon = 1e-15);
        assert_abs_diff_eq!(y[1].re, 7.0, epsilon = 1e-15);
    }

    #[test]
    fn test_add() {
        let a = SparseMatrix::from_triplets(2, 2, &[0, 1], &[0, 1], &[c(1.0, 0.0), c(2.0, 0.0)]);
        let b = SparseMatrix::from_triplets(2, 2, &[0, 1], &[0, 1], &[c(3.0, 0.0), c(4.0, 0.0)]);
        let c_mat = a.add(&b).unwrap();
        let d = c_mat.to_dense();
        assert_abs_diff_eq!(d[(0, 0)].re, 4.0, epsilon = 1e-15);
        assert_abs_diff_eq!(d[(1, 1)].re, 6.0, epsilon = 1e-15);
    }

    #[test]
    fn test_scale() {
        let sp = SparseMatrix::from_triplets(2, 2, &[0, 1], &[0, 1], &[c(1.0, 0.0), c(2.0, 0.0)]);
        let scaled = sp.scale(c(2.0, 0.0));
        let d = scaled.to_dense();
        assert_abs_diff_eq!(d[(0, 0)].re, 2.0, epsilon = 1e-15);
        assert_abs_diff_eq!(d[(1, 1)].re, 4.0, epsilon = 1e-15);
    }

    #[test]
    fn test_from_dense() {
        let mut dense = Array2::zeros((3, 3));
        dense[(0, 0)] = c(1.0, 0.0);
        dense[(1, 2)] = c(0.5, 0.3);
        let sp = SparseMatrix::from_dense(&dense, 1e-15);
        assert_eq!(sp.nnz(), 2);
        let d2 = sp.to_dense();
        assert_abs_diff_eq!(d2[(0, 0)].re, 1.0, epsilon = 1e-15);
        assert_abs_diff_eq!(d2[(1, 2)].re, 0.5, epsilon = 1e-15);
        assert_abs_diff_eq!(d2[(1, 2)].im, 0.3, epsilon = 1e-15);
    }
}
