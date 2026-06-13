//! General dynamic-rank tensor stored in row-major (C) order.

use ndarray::{Array1, Array2, Array3, Array4};
use quantars_core::{QuantaError, Result};

use crate::C64;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Compute the row-major flat index from a multi-index and shape.
fn flat_index(shape: &[usize], idx: &[usize]) -> Result<usize> {
    if shape.len() != idx.len() {
        return Err(QuantaError::DimensionMessage(format!(
            "flat_index: rank mismatch: shape rank {} vs index rank {}",
            shape.len(),
            idx.len()
        )));
    }
    let mut flat = 0usize;
    let mut stride = 1usize;
    for (&i, &s) in idx.iter().zip(shape.iter()).rev() {
        if i >= s {
            return Err(QuantaError::IndexOutOfBounds { index: i, size: s });
        }
        flat += i * stride;
        stride *= s;
    }
    Ok(flat)
}

// ---------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------

/// A dense complex tensor with arbitrary rank, stored in row-major order.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<C64>,
}

impl Tensor {
    /// Create a tensor with the given shape and flat data (row-major).
    pub fn new(shape: Vec<usize>, data: Vec<C64>) -> Result<Self> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(QuantaError::DimensionMessage(format!(
                "Tensor::new: data length {} does not match shape {:?} (product = {})",
                data.len(),
                shape,
                expected
            )));
        }
        Ok(Self { shape, data })
    }

    /// Create a zero tensor with the given shape.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self {
            shape,
            data: vec![C64::new(0.0, 0.0); n],
        }
    }

    // --- ndarray conversions ------------------------------------------------

    pub fn from_array1(a: &Array1<C64>) -> Self {
        Self {
            shape: vec![a.len()],
            data: a.iter().cloned().collect(),
        }
    }

    pub fn from_array2(a: &Array2<C64>) -> Self {
        let (r, c) = a.dim();
        let data: Vec<C64> = a.iter().cloned().collect();
        Self {
            shape: vec![r, c],
            data,
        }
    }

    pub fn from_array3(a: &Array3<C64>) -> Self {
        let (d0, d1, d2) = a.dim();
        let data: Vec<C64> = a.iter().cloned().collect();
        Self {
            shape: vec![d0, d1, d2],
            data,
        }
    }

    pub fn from_array4(a: &Array4<C64>) -> Self {
        let (d0, d1, d2, d3) = a.dim();
        let data: Vec<C64> = a.iter().cloned().collect();
        Self {
            shape: vec![d0, d1, d2, d3],
            data,
        }
    }

    pub fn to_array2(&self) -> Result<Array2<C64>> {
        if self.shape.len() != 2 {
            return Err(QuantaError::DimensionMessage(format!(
                "to_array2: tensor has rank {}, expected 2",
                self.shape.len()
            )));
        }
        let (r, c) = (self.shape[0], self.shape[1]);
        let mut out = Array2::zeros((r, c));
        for i in 0..r {
            for j in 0..c {
                out[(i, j)] = self.data[i * c + j];
            }
        }
        Ok(out)
    }

    pub fn to_array3(&self) -> Result<Array3<C64>> {
        if self.shape.len() != 3 {
            return Err(QuantaError::DimensionMessage(format!(
                "to_array3: tensor has rank {}, expected 3",
                self.shape.len()
            )));
        }
        let (d0, d1, d2) = (self.shape[0], self.shape[1], self.shape[2]);
        let mut out = Array3::zeros((d0, d1, d2));
        for i in 0..d0 {
            for j in 0..d1 {
                for k in 0..d2 {
                    out[(i, j, k)] = self.data[i * d1 * d2 + j * d2 + k];
                }
            }
        }
        Ok(out)
    }

    // --- Metadata -----------------------------------------------------------

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    // --- Element access -----------------------------------------------------

    pub fn get(&self, idx: &[usize]) -> Result<C64> {
        let flat = flat_index(&self.shape, idx)?;
        Ok(self.data[flat])
    }

    pub fn set(&mut self, idx: &[usize], val: C64) -> Result<()> {
        let flat = flat_index(&self.shape, idx)?;
        self.data[flat] = val;
        Ok(())
    }

    // --- Structural operations ----------------------------------------------

    /// Reshape to a new shape with the same total number of elements.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self> {
        let new_n: usize = new_shape.iter().product();
        if new_n != self.data.len() {
            return Err(QuantaError::DimensionMessage(format!(
                "reshape: total elements {} != new total {}",
                self.data.len(),
                new_n
            )));
        }
        Ok(Self {
            shape: new_shape,
            data: self.data.clone(),
        })
    }

    /// Permute (transpose) axes.  `perm[i]` is the source axis for output axis `i`.
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        let rank = self.shape.len();
        if perm.len() != rank {
            return Err(QuantaError::DimensionMessage(format!(
                "permute: perm length {} != tensor rank {}",
                perm.len(),
                rank
            )));
        }
        // Validate perm is a valid permutation.
        let mut seen = vec![false; rank];
        for &p in perm {
            if p >= rank {
                return Err(QuantaError::DimensionMessage(format!(
                    "permute: axis {} out of range for rank {}",
                    p, rank
                )));
            }
            if seen[p] {
                return Err(QuantaError::DimensionMessage(format!(
                    "permute: duplicate axis {} in permutation",
                    p
                )));
            }
            seen[p] = true;
        }

        // Build new shape.
        let new_shape: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        let new_n: usize = new_shape.iter().product();
        let mut new_data = vec![C64::new(0.0, 0.0); new_n];

        // Compute strides for old tensor (row-major).
        let old_strides = Self::compute_strides(&self.shape);
        let new_strides = Self::compute_strides(&new_shape);

        // Iterate over all elements of the new tensor.
        // For each new multi-index `new_idx`, the corresponding old multi-index
        // is: old_idx[perm[i]] = new_idx[i].
        let mut new_idx = vec![0usize; rank];
        for (flat_new, slot) in new_data.iter_mut().enumerate() {
            // Decode flat_new into new_idx.
            let mut rem = flat_new;
            for i in 0..rank {
                new_idx[i] = rem / new_strides[i];
                rem %= new_strides[i];
            }
            // Map to old multi-index.
            let mut old_flat = 0usize;
            for (new_axis, &src_axis) in perm.iter().enumerate() {
                old_flat += new_idx[new_axis] * old_strides[src_axis];
            }
            *slot = self.data[old_flat];
        }

        Ok(Self {
            shape: new_shape,
            data: new_data,
        })
    }

    /// Contract `self` and `other` along specified axes.
    ///
    /// `self_axes[k]` is contracted with `other_axes[k]`.
    /// The contracted axes must have matching sizes.
    /// Output axes: remaining axes of `self` (in order) followed by remaining axes of `other`.
    pub fn contract(
        &self,
        other: &Tensor,
        self_axes: &[usize],
        other_axes: &[usize],
    ) -> Result<Tensor> {
        if self_axes.len() != other_axes.len() {
            return Err(QuantaError::DimensionMessage(
                "contract: self_axes and other_axes must have same length".into(),
            ));
        }
        // Validate contracted dimensions match.
        for (k, (&sa, &oa)) in self_axes.iter().zip(other_axes.iter()).enumerate() {
            if sa >= self.shape.len() {
                return Err(QuantaError::DimensionMessage(format!(
                    "contract: self_axes[{}] = {} out of range (rank {})",
                    k,
                    sa,
                    self.shape.len()
                )));
            }
            if oa >= other.shape.len() {
                return Err(QuantaError::DimensionMessage(format!(
                    "contract: other_axes[{}] = {} out of range (rank {})",
                    k,
                    oa,
                    other.shape.len()
                )));
            }
            if self.shape[sa] != other.shape[oa] {
                return Err(QuantaError::DimensionMessage(format!(
                    "contract: dimension mismatch on contracted axes: self dim {} = {}, other dim {} = {}",
                    sa, self.shape[sa], oa, other.shape[oa]
                )));
            }
        }

        // Free axes (not contracted).
        let self_free: Vec<usize> = (0..self.shape.len())
            .filter(|a| !self_axes.contains(a))
            .collect();
        let other_free: Vec<usize> = (0..other.shape.len())
            .filter(|a| !other_axes.contains(a))
            .collect();

        // Output shape.
        let mut out_shape: Vec<usize> = self_free.iter().map(|&a| self.shape[a]).collect();
        out_shape.extend(other_free.iter().map(|&a| other.shape[a]));

        let out_len: usize = if out_shape.is_empty() {
            1
        } else {
            out_shape.iter().product()
        };
        let mut out_data = vec![C64::new(0.0, 0.0); out_len];

        // Sizes of contracted axes.
        let contract_sizes: Vec<usize> = self_axes.iter().map(|&a| self.shape[a]).collect();
        let contract_total: usize = if contract_sizes.is_empty() {
            1
        } else {
            contract_sizes.iter().product()
        };

        let self_strides = Self::compute_strides(&self.shape);
        let other_strides = Self::compute_strides(&other.shape);
        let out_strides = if out_shape.is_empty() {
            vec![1usize; 0]
        } else {
            Self::compute_strides(&out_shape)
        };

        // Iterate over output multi-index (free axes).
        let n_self_free = self_free.len();
        let n_other_free = other_free.len();
        let n_out = n_self_free + n_other_free;

        let mut out_idx = vec![0usize; n_out];

        for (flat_out, out_slot) in out_data.iter_mut().enumerate().take(out_len) {
            // Decode flat_out.
            if !out_shape.is_empty() {
                let mut rem = flat_out;
                for i in 0..n_out {
                    out_idx[i] = rem / out_strides[i];
                    rem %= out_strides[i];
                }
            }

            // Build partial self index and other index for free axes.
            let mut self_base_flat = 0usize;
            for (fi, &ax) in self_free.iter().enumerate() {
                self_base_flat += out_idx[fi] * self_strides[ax];
            }
            let mut other_base_flat = 0usize;
            for (fi, &ax) in other_free.iter().enumerate() {
                other_base_flat += out_idx[n_self_free + fi] * other_strides[ax];
            }

            // Accumulate over contracted indices.
            let mut sum = C64::new(0.0, 0.0);

            let mut c_idx = vec![0usize; self_axes.len()];
            for flat_c in 0..contract_total {
                // Decode contracted index.
                if !contract_sizes.is_empty() {
                    let mut rem = flat_c;
                    let mut tmp_strides = vec![1usize; self_axes.len()];
                    for i in (0..self_axes.len() - 1).rev() {
                        tmp_strides[i] = tmp_strides[i + 1] * contract_sizes[i + 1];
                    }
                    for i in 0..self_axes.len() {
                        c_idx[i] = rem / tmp_strides[i];
                        rem %= tmp_strides[i];
                    }
                }

                let mut self_flat = self_base_flat;
                let mut other_flat = other_base_flat;
                for (k, &ci) in c_idx.iter().enumerate() {
                    self_flat += ci * self_strides[self_axes[k]];
                    other_flat += ci * other_strides[other_axes[k]];
                }
                sum += self.data[self_flat] * other.data[other_flat];
            }

            *out_slot = sum;
        }

        Ok(Tensor {
            shape: out_shape,
            data: out_data,
        })
    }

    // --- Internal helpers ---------------------------------------------------

    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let n = shape.len();
        if n == 0 {
            return vec![];
        }
        let mut strides = vec![1usize; n];
        for i in (0..n - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    #[test]
    fn test_zeros_and_get_set() {
        let mut t = Tensor::zeros(vec![2, 3]);
        assert_eq!(t.rank(), 2);
        assert_eq!(t.len(), 6);
        t.set(&[1, 2], c(5.0, 0.0)).unwrap();
        assert_eq!(t.get(&[1, 2]).unwrap(), c(5.0, 0.0));
        assert_eq!(t.get(&[0, 0]).unwrap(), c(0.0, 0.0));
    }

    #[test]
    fn test_reshape() {
        let t = Tensor::new(vec![2, 3], (0..6).map(|i| c(i as f64, 0.0)).collect()).unwrap();
        let r = t.reshape(vec![3, 2]).unwrap();
        assert_eq!(r.shape(), &[3, 2]);
        assert_eq!(r.data, t.data);
    }

    #[test]
    fn test_permute() {
        // 2x3 tensor, permute to 3x2
        let data: Vec<C64> = (0..6).map(|i| c(i as f64, 0.0)).collect();
        let t = Tensor::new(vec![2, 3], data).unwrap();
        let p = t.permute(&[1, 0]).unwrap();
        assert_eq!(p.shape(), &[3, 2]);
        // p[i,j] = t[j,i]
        for i in 0..3 {
            for j in 0..2 {
                assert_eq!(p.get(&[i, j]).unwrap(), t.get(&[j, i]).unwrap());
            }
        }
    }

    #[test]
    fn test_contract_matrix_mul() {
        // Contract two 2x2 matrices along axis 1 of A and axis 0 of B = matrix multiply
        let a_data: Vec<C64> = vec![c(1.0, 0.0), c(2.0, 0.0), c(3.0, 0.0), c(4.0, 0.0)];
        let b_data: Vec<C64> = vec![c(1.0, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(1.0, 0.0)];
        let a = Tensor::new(vec![2, 2], a_data).unwrap();
        let b = Tensor::new(vec![2, 2], b_data).unwrap();
        let c_tensor = a.contract(&b, &[1], &[0]).unwrap();
        assert_eq!(c_tensor.shape(), &[2, 2]);
        // A * I = A
        for (orig, res) in a.data.iter().zip(c_tensor.data.iter()) {
            let diff = (orig.re - res.re).abs() + (orig.im - res.im).abs();
            assert!(diff < 1e-12);
        }
    }
}
