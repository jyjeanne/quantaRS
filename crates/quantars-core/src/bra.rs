use ndarray::Array1;

use crate::error::QuantaError;
use crate::error::Result;
use crate::ket::Ket;
use crate::scalar::C64;

/// A quantum dual (row) vector in a finite-dimensional Hilbert space.
/// Stores the complex conjugates of the ket components so that
/// `inner_ket` is a simple dot product.
#[derive(Debug, Clone)]
pub struct Bra {
    /// Stores conj(ket_i) for each component.
    data: Array1<C64>,
}

impl Bra {
    /// Construct a Bra from a Ket by taking the complex conjugate of each component.
    pub fn from_ket(ket: &Ket) -> Self {
        Self {
            data: ket.data().mapv(|c| c.conj()),
        }
    }

    /// Return the dimension of this bra.
    pub fn dim(&self) -> usize {
        self.data.len()
    }

    /// Return a reference to the underlying conjugate data array.
    pub fn data(&self) -> &Array1<C64> {
        &self.data
    }

    /// Compute the inner product <bra|ket> = sum_i bra_i * ket_i.
    /// Since `self.data` already stores conj(original_ket_i) this is a
    /// plain element-wise multiply-and-sum.
    pub fn inner_ket(&self, ket: &Ket) -> Result<C64> {
        if self.dim() != ket.dim() {
            return Err(QuantaError::DimensionMismatch {
                expected: self.dim(),
                got: ket.dim(),
            });
        }
        let val = self
            .data
            .iter()
            .zip(ket.data().iter())
            .map(|(b, k)| b * k)
            .sum();
        Ok(val)
    }

    /// Convert back to a Ket by conjugating each component again.
    pub fn to_ket(&self) -> Ket {
        let data = self.data.mapv(|c| c.conj());
        // Safety: Bra was constructed from a valid (non-empty) Ket, so dim > 0.
        Ket::new(data).expect("Bra always has non-zero dimension")
    }
}
