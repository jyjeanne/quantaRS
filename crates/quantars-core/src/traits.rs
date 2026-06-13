/// Common interface for quantum state representations.
pub trait QuantumState {
    /// Hilbert-space dimension.
    fn dim(&self) -> usize;
    /// Euclidean norm of the state vector.
    fn norm(&self) -> f64;
    /// Normalize the state in place. Returns an error if the norm is zero.
    fn normalize(&mut self) -> crate::Result<()>;
}

/// Time-evolution under a generator (typically a Hamiltonian).
pub trait Evolvable {
    /// Evolve `state` by a time step `dt`, returning the new state.
    fn evolve(&self, state: &crate::Ket, dt: f64) -> crate::Result<crate::Ket>;
}

/// An observable quantity whose expectation value can be computed.
pub trait QuantumObservable {
    /// Compute the expectation value <state|O|state>.
    fn expectation(&self, state: &crate::Ket) -> crate::Result<crate::C64>;

    /// Compute the variance Var(O) = <O^2> - <O>^2.
    ///
    /// The default implementation returns 0.0 as a stub.  Implementors
    /// should override this with a correct formula, e.g.:
    /// ```ignore
    /// let exp  = self.expectation(state)?.re;
    /// let exp2 = self.compose(self)?.expectation(state)?.re;
    /// Ok(exp2 - exp * exp)
    /// ```
    fn variance(&self, state: &crate::Ket) -> crate::Result<f64> {
        let _ = state; // suppress unused warning in default impl
        Ok(0.0)
    }
}

/// A physical system defined by a Hamiltonian.
pub trait HamiltonianSystem {
    /// Return the system Hamiltonian.
    fn hamiltonian(&self) -> crate::Hamiltonian;
    /// Number of sites (or subsystems).
    fn n_sites(&self) -> usize;
    /// Physical (local) Hilbert-space dimension per site.
    fn phys_dim(&self) -> usize;
}

/// A quantum measurement described by a complete set of projectors or POVMs.
pub trait Measurement {
    /// The type of classical outcome produced by a measurement.
    type Outcome;

    /// Return the probability distribution over all outcomes for the given state.
    fn probabilities(&self, state: &crate::Ket) -> crate::Result<Vec<f64>>;

    /// Sample a single outcome and return both the outcome and the
    /// post-measurement (collapsed) state.
    fn measure(
        &self,
        state: &crate::Ket,
        rng: &mut impl rand::Rng,
    ) -> crate::Result<(Self::Outcome, crate::Ket)>;
}
