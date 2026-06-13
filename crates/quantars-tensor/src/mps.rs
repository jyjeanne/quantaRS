//! Matrix Product States (MPS) for 1D quantum systems.
//!
//! Convention: site tensor A[i] has shape [chi_L, d, chi_R].
//! Boundary: A[0] has chi_L = 1, A[N-1] has chi_R = 1.

use ndarray::{Array1, Array2, Array3};
use quantars_core::{QuantaError, Result};

use crate::C64;

// ---------------------------------------------------------------------------
// QR decomposition (modified Gram–Schmidt)
// ---------------------------------------------------------------------------

/// QR decomposition of `m` (rows × cols).
/// Returns (Q, R) where Q is [rows × k], R is [k × cols], k = min(rows, cols).
/// Columns of Q are orthonormal.
fn qr_decompose(m: &Array2<C64>) -> (Array2<C64>, Array2<C64>) {
    let (rows, cols) = m.dim();
    let k = rows.min(cols);

    let mut q = Array2::<C64>::zeros((rows, k));
    let mut r = Array2::<C64>::zeros((k, cols));

    // Copy columns into working storage.
    let mut a_cols: Vec<Vec<C64>> = (0..cols)
        .map(|j| m.column(j).iter().cloned().collect())
        .collect();

    for i in 0..k {
        // q[:,i] = a_cols[i] (already has previous projections subtracted)
        let col_i = a_cols[i].clone();
        // Compute norm.
        let norm_sq: f64 = col_i.iter().map(|z| z.norm_sqr()).sum();
        let norm = norm_sq.sqrt();

        let unit: Vec<C64> = if norm < 1e-14 {
            col_i.iter().map(|_| C64::new(0.0, 0.0)).collect()
        } else {
            col_i.iter().map(|z| z / norm).collect()
        };

        // Store q[:,i]
        for row in 0..rows {
            q[(row, i)] = unit[row];
        }

        // r[i,j] = <q[:,i], m[:,j]> for j >= i
        for j in i..cols {
            let dot: C64 = unit
                .iter()
                .zip(m.column(j).iter())
                .map(|(u, v)| u.conj() * v)
                .sum();
            r[(i, j)] = dot;
        }

        // Subtract projection from remaining columns: a_cols[j] -= r[i,j] * q[:,i]
        for j in (i + 1)..cols {
            let rij = r[(i, j)];
            for row in 0..rows {
                a_cols[j][row] -= rij * unit[row];
            }
        }
    }

    (q, r)
}

/// LQ decomposition: returns (L, Q) where L is [rows × k], Q is [k × cols].
/// Implemented as QR of m^T then transposed.
fn lq_decompose(m: &Array2<C64>) -> (Array2<C64>, Array2<C64>) {
    // m = L * Q  ⟺  m^T = Q^T * L^T = QR form of m^T
    let mt = adjoint(m); // cols × rows
    let (q, r) = qr_decompose(&mt);
    // m^T = Q * R  →  m = R^T * Q^T  = L * Q_out
    // L = R^T (cols × k), Q_out = Q^T (k × rows... wait, shape check)
    // q: [cols × k], r: [k × rows]
    // m = (Q * R)^T = R^T * Q^T
    // R^T: [rows × k], Q^T: [k × cols]
    let l = adjoint(&r); // rows × k
    let q_out = adjoint(&q); // k × cols
    (l, q_out)
}

/// Conjugate transpose of a complex matrix.
fn adjoint(m: &Array2<C64>) -> Array2<C64> {
    let (rows, cols) = m.dim();
    let mut out = Array2::<C64>::zeros((cols, rows));
    for r in 0..rows {
        for c in 0..cols {
            out[(c, r)] = m[(r, c)].conj();
        }
    }
    out
}

/// Matrix multiply A (m×k) * B (k×n) → (m×n).
fn matmul(a: &Array2<C64>, b: &Array2<C64>) -> Array2<C64> {
    let (m, k) = a.dim();
    let (k2, n) = b.dim();
    assert_eq!(k, k2, "matmul: dimension mismatch {} vs {}", k, k2);
    let mut out = Array2::<C64>::zeros((m, n));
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
// MPS
// ---------------------------------------------------------------------------

/// Matrix Product State for a 1D system of `n_sites` sites.
///
/// Each site tensor has shape `[chi_L, phys_dim, chi_R]`.
pub struct Mps {
    tensors: Vec<Array3<C64>>,
    pub n_sites: usize,
    pub phys_dim: usize,
}

impl Mps {
    // --- Constructors -------------------------------------------------------

    /// Create a product state. Each entry in `states` is a single-site state
    /// vector of length `phys_dim`. All site tensors get shape [1, d, 1].
    pub fn product_state(states: &[Array1<C64>]) -> Self {
        let n = states.len();
        assert!(n > 0, "product_state: need at least one site");
        let d = states[0].len();
        let tensors: Vec<Array3<C64>> = states
            .iter()
            .map(|s| {
                let mut t = Array3::<C64>::zeros((1, d, 1));
                for (si, &v) in s.iter().enumerate() {
                    t[(0, si, 0)] = v;
                }
                t
            })
            .collect();
        Mps {
            n_sites: n,
            phys_dim: d,
            tensors,
        }
    }

    /// Construct an MPS directly from raw tensors (internal use).
    pub(crate) fn from_raw_tensors(
        tensors: Vec<Array3<C64>>,
        n_sites: usize,
        phys_dim: usize,
    ) -> Self {
        Mps {
            tensors,
            n_sites,
            phys_dim,
        }
    }

    /// Random MPS with bond dimension `bond_dim`, left-canonicalized.
    pub fn random(
        n_sites: usize,
        phys_dim: usize,
        bond_dim: usize,
        rng: &mut impl rand::Rng,
    ) -> Self {
        let mut tensors: Vec<Array3<C64>> = Vec::with_capacity(n_sites);
        let mut chi_l = 1usize;
        for i in 0..n_sites {
            let chi_r = if i == n_sites - 1 { 1 } else { bond_dim };
            let mut t = Array3::<C64>::zeros((chi_l, phys_dim, chi_r));
            for v in t.iter_mut() {
                let re: f64 = rng.random::<f64>() * 2.0 - 1.0;
                let im: f64 = rng.random::<f64>() * 2.0 - 1.0;
                *v = C64::new(re, im);
            }
            tensors.push(t);
            chi_l = chi_r;
        }
        let mut mps = Mps {
            n_sites,
            phys_dim,
            tensors,
        };
        // Left-canonicalize (ignore errors from degenerate random tensors).
        let _ = mps.canonicalize_left(n_sites - 1);
        mps
    }

    // --- Accessors ----------------------------------------------------------

    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    pub fn phys_dim(&self) -> usize {
        self.phys_dim
    }

    /// Returns bond dimensions chi[0..=N], where chi[0] = chi[N] = 1.
    pub fn bond_dims(&self) -> Vec<usize> {
        let mut dims = Vec::with_capacity(self.n_sites + 1);
        dims.push(1usize); // left boundary
        for t in &self.tensors {
            let (_, _, chi_r) = t.dim();
            dims.push(chi_r);
        }
        dims
    }

    pub fn max_bond_dim(&self) -> usize {
        self.tensors.iter().map(|t| t.dim().2).max().unwrap_or(1)
    }

    pub fn site_tensor(&self, i: usize) -> &Array3<C64> {
        &self.tensors[i]
    }

    pub fn site_tensor_mut(&mut self, i: usize) -> &mut Array3<C64> {
        &mut self.tensors[i]
    }

    // --- Norms and overlaps -------------------------------------------------

    /// Compute ⟨self|self⟩ (norm squared) by contracting transfer matrices.
    pub fn norm_sq(&self) -> f64 {
        // Left boundary: 1×1 identity.
        let mut env = Array2::<C64>::eye(1); // [chi, chi]

        for t in &self.tensors {
            let (chi_l, d, chi_r) = t.dim();
            // New env: [chi_r, chi_r]
            // env'[b, b'] = sum_{a,a',s} env[a,a'] * conj(t[a,s,b]) * t[a',s,b']
            let mut new_env = Array2::<C64>::zeros((chi_r, chi_r));
            for b in 0..chi_r {
                for bp in 0..chi_r {
                    let mut s = C64::new(0.0, 0.0);
                    for a in 0..chi_l {
                        for ap in 0..chi_l {
                            let e = env[(a, ap)];
                            if e.norm_sqr() == 0.0 && a != ap {
                                continue;
                            }
                            for si in 0..d {
                                s += e * t[(a, si, b)].conj() * t[(ap, si, bp)];
                            }
                        }
                    }
                    new_env[(b, bp)] = s;
                }
            }
            env = new_env;
        }

        // env is 1×1 at the end.
        env[(0, 0)].re
    }

    pub fn norm(&self) -> f64 {
        self.norm_sq().abs().sqrt()
    }

    /// Compute ⟨self|other⟩.
    pub fn overlap(&self, other: &Mps) -> Result<C64> {
        if self.n_sites != other.n_sites {
            return Err(QuantaError::DimensionMessage(format!(
                "overlap: n_sites mismatch {} vs {}",
                self.n_sites, other.n_sites
            )));
        }
        if self.phys_dim != other.phys_dim {
            return Err(QuantaError::DimensionMessage(format!(
                "overlap: phys_dim mismatch {} vs {}",
                self.phys_dim, other.phys_dim
            )));
        }

        // env[a, a'] = scalar, start 1×1
        let mut env = Array2::<C64>::eye(1);

        for i in 0..self.n_sites {
            let bra = &self.tensors[i]; // conjugated
            let ket = &other.tensors[i];
            let (chi_l_bra, d, chi_r_bra) = bra.dim();
            let (chi_l_ket, _d2, chi_r_ket) = ket.dim();

            let mut new_env = Array2::<C64>::zeros((chi_r_bra, chi_r_ket));
            for b in 0..chi_r_bra {
                for bp in 0..chi_r_ket {
                    let mut s = C64::new(0.0, 0.0);
                    for a in 0..chi_l_bra {
                        for ap in 0..chi_l_ket {
                            let e = env[(a, ap)];
                            for si in 0..d {
                                s += e * bra[(a, si, b)].conj() * ket[(ap, si, bp)];
                            }
                        }
                    }
                    new_env[(b, bp)] = s;
                }
            }
            env = new_env;
        }

        Ok(env[(0, 0)])
    }

    // --- Canonicalization ---------------------------------------------------

    /// Left-canonicalize sites `0..end` (exclusive).
    pub fn canonicalize_left(&mut self, end: usize) -> Result<()> {
        for i in 0..end {
            let (chi_l, d, chi_r) = self.tensors[i].dim();
            // Reshape A[i] as [chi_l * d, chi_r].
            let m = {
                let mut mat = Array2::<C64>::zeros((chi_l * d, chi_r));
                for a in 0..chi_l {
                    for s in 0..d {
                        for b in 0..chi_r {
                            mat[(a * d + s, b)] = self.tensors[i][(a, s, b)];
                        }
                    }
                }
                mat
            };

            let (q, r) = qr_decompose(&m);
            let new_chi = q.ncols(); // min(chi_l*d, chi_r)

            // Update A[i] = reshape Q as [chi_l, d, new_chi].
            let mut new_t = Array3::<C64>::zeros((chi_l, d, new_chi));
            for a in 0..chi_l {
                for s in 0..d {
                    for b in 0..new_chi {
                        new_t[(a, s, b)] = q[(a * d + s, b)];
                    }
                }
            }
            self.tensors[i] = new_t;

            if i + 1 < self.n_sites {
                // Multiply R into A[i+1]: A[i+1][a,s,j] = sum_b R[a,b] * A[i+1][b,s,j]
                let next = &self.tensors[i + 1];
                let (chi_l2, d2, chi_r2) = next.dim();
                // Flatten next: [chi_l2, d2*chi_r2]
                let mut next_mat = Array2::<C64>::zeros((chi_l2, d2 * chi_r2));
                for a in 0..chi_l2 {
                    for s in 0..d2 {
                        for b in 0..chi_r2 {
                            next_mat[(a, s * chi_r2 + b)] = next[(a, s, b)];
                        }
                    }
                }
                // Check dimension compatibility.
                if r.ncols() != next_mat.nrows() {
                    return Err(QuantaError::DimensionMessage(format!(
                        "canonicalize_left: R cols {} != next tensor chi_L {}",
                        r.ncols(),
                        next_mat.nrows()
                    )));
                }
                let prod = matmul(&r, &next_mat); // [new_chi, d2*chi_r2]
                let new_chi_l = prod.nrows();
                let mut new_next = Array3::<C64>::zeros((new_chi_l, d2, chi_r2));
                for a in 0..new_chi_l {
                    for s in 0..d2 {
                        for b in 0..chi_r2 {
                            new_next[(a, s, b)] = prod[(a, s * chi_r2 + b)];
                        }
                    }
                }
                self.tensors[i + 1] = new_next;
            }
        }
        Ok(())
    }

    /// Right-canonicalize sites `start..n_sites`.
    pub fn canonicalize_right(&mut self, start: usize) -> Result<()> {
        for i in (start..self.n_sites).rev() {
            let (chi_l, d, chi_r) = self.tensors[i].dim();
            // Reshape A[i] as [chi_l, d * chi_r].
            let m = {
                let mut mat = Array2::<C64>::zeros((chi_l, d * chi_r));
                for a in 0..chi_l {
                    for s in 0..d {
                        for b in 0..chi_r {
                            mat[(a, s * chi_r + b)] = self.tensors[i][(a, s, b)];
                        }
                    }
                }
                mat
            };

            let (l, q) = lq_decompose(&m);
            // l: [chi_l, new_chi], q: [new_chi, d*chi_r]
            let new_chi = q.nrows();

            // Update A[i] = reshape Q as [new_chi, d, chi_r].
            let mut new_t = Array3::<C64>::zeros((new_chi, d, chi_r));
            for a in 0..new_chi {
                for s in 0..d {
                    for b in 0..chi_r {
                        new_t[(a, s, b)] = q[(a, s * chi_r + b)];
                    }
                }
            }
            self.tensors[i] = new_t;

            if i > 0 {
                // Multiply L into A[i-1]: A[i-1][a,s,b] = sum_c A[i-1][a,s,c] * L[c,b]
                let prev = &self.tensors[i - 1];
                let (chi_l_prev, d_prev, chi_r_prev) = prev.dim();
                // Flatten prev: [chi_l_prev * d_prev, chi_r_prev]
                let mut prev_mat = Array2::<C64>::zeros((chi_l_prev * d_prev, chi_r_prev));
                for a in 0..chi_l_prev {
                    for s in 0..d_prev {
                        for b in 0..chi_r_prev {
                            prev_mat[(a * d_prev + s, b)] = prev[(a, s, b)];
                        }
                    }
                }
                let prod = matmul(&prev_mat, &l); // [chi_l_prev*d_prev, new_chi]
                let new_chi_r = prod.ncols();
                let mut new_prev = Array3::<C64>::zeros((chi_l_prev, d_prev, new_chi_r));
                for a in 0..chi_l_prev {
                    for s in 0..d_prev {
                        for b in 0..new_chi_r {
                            new_prev[(a, s, b)] = prod[(a * d_prev + s, b)];
                        }
                    }
                }
                self.tensors[i - 1] = new_prev;
            }
        }
        Ok(())
    }

    /// Bring MPS into mixed-canonical form centered on site `center`.
    pub fn mixed_canonical(&mut self, center: usize) -> Result<()> {
        self.canonicalize_left(center)?;
        if center + 1 < self.n_sites {
            self.canonicalize_right(center + 1)?;
        }
        Ok(())
    }

    /// Truncate the bond between site `site` and `site+1` to at most `max_chi`.
    /// Returns the truncation error (sqrt of discarded weight / total weight).
    pub fn truncate_bond(&mut self, site: usize, max_chi: usize) -> Result<f64> {
        if site + 1 >= self.n_sites {
            return Err(QuantaError::InvalidState(format!(
                "truncate_bond: site {} has no right neighbour (n_sites = {})",
                site, self.n_sites
            )));
        }

        let (chi_l, d, chi_mid) = self.tensors[site].dim();
        let (_chi_mid2, d2, chi_r) = self.tensors[site + 1].dim();

        // Build two-site tensor Theta [chi_l*d, d2*chi_r] for SVD.
        // Theta_{a s1, s2 b} = sum_c A[site]_{a,s1,c} * A[site+1]_{c,s2,b}
        let mut theta = Array2::<C64>::zeros((chi_l * d, d2 * chi_r));
        for a in 0..chi_l {
            for s1 in 0..d {
                for s2 in 0..d2 {
                    for b in 0..chi_r {
                        let mut val = C64::new(0.0, 0.0);
                        for c in 0..chi_mid {
                            val +=
                                self.tensors[site][(a, s1, c)] * self.tensors[site + 1][(c, s2, b)];
                        }
                        theta[(a * d + s1, s2 * chi_r + b)] = val;
                    }
                }
            }
        }

        // SVD via quantars_linalg.
        let svd_result = quantars_linalg::truncated_svd(&theta, max_chi)?;

        let k = svd_result.s.len();
        let s_full = {
            // Full SVD to compute total weight.
            let full = quantars_linalg::svd(&theta)?;
            full.s
        };
        let total_weight: f64 = s_full.iter().map(|&v| v * v).sum();
        let kept_weight: f64 = svd_result.s.iter().map(|&v| v * v).sum();
        let discarded = (total_weight - kept_weight).max(0.0);
        let trunc_error = if total_weight > 0.0 {
            (discarded / total_weight).sqrt()
        } else {
            0.0
        };

        // A[site] = reshape U[:,0:k] as [chi_l, d, k]
        let u = &svd_result.u; // [chi_l*d, k]
        let mut new_left = Array3::<C64>::zeros((chi_l, d, k));
        for a in 0..chi_l {
            for s1 in 0..d {
                for b in 0..k {
                    new_left[(a, s1, b)] = u[(a * d + s1, b)];
                }
            }
        }

        // A[site+1] = reshape diag(s) * Vh as [k, d2, chi_r]
        // diag(s) * Vh: row i of Vh scaled by s[i]
        let vh = &svd_result.vh; // [k, d2*chi_r]
        let mut new_right = Array3::<C64>::zeros((k, d2, chi_r));
        for c in 0..k {
            let sc = C64::new(svd_result.s[c], 0.0);
            for s2 in 0..d2 {
                for b in 0..chi_r {
                    new_right[(c, s2, b)] = sc * vh[(c, s2 * chi_r + b)];
                }
            }
        }

        self.tensors[site] = new_left;
        self.tensors[site + 1] = new_right;

        Ok(trunc_error)
    }

    // --- State vector conversion --------------------------------------------

    /// Contract all site tensors to produce the full state vector (size d^N).
    pub fn to_state_vector(&self) -> Array1<C64> {
        // Start with the first site tensor reshaped to [1, d].
        // Then iteratively contract.
        let d = self.phys_dim;
        let n = self.n_sites;

        // current: [chi, physical_so_far] but we'll track as a 2D array
        // rows = virtual bond, cols = combined physical index
        // Actually track as [chi_R, d^k].
        let t0 = &self.tensors[0]; // [1, d, chi_R]
        let chi_r0 = t0.dim().2;
        // v[b, s] = t0[0, s, b]
        let mut v = Array2::<C64>::zeros((chi_r0, d));
        for s in 0..d {
            for b in 0..chi_r0 {
                v[(b, s)] = t0[(0, s, b)];
            }
        }
        // v has shape [chi_R, phys_so_far=d]

        for i in 1..n {
            let t = &self.tensors[i]; // [chi_L, d, chi_R]
            let (chi_l, _d, chi_r) = t.dim();
            let phys_so_far = v.ncols();
            // new_v[b', s_combined] = sum_{a} v[a, s_prev] * t[a, s_new, b']
            // combined index: s_prev * d + s_new
            let new_phys = phys_so_far * d;
            let mut new_v = Array2::<C64>::zeros((chi_r, new_phys));
            for a in 0..chi_l {
                for s_prev in 0..phys_so_far {
                    for s_new in 0..d {
                        let phys_idx = s_prev * d + s_new;
                        for b in 0..chi_r {
                            new_v[(b, phys_idx)] += v[(a, s_prev)] * t[(a, s_new, b)];
                        }
                    }
                }
            }
            v = new_v;
        }

        // v should now be [1, d^N]. Extract the state vector.
        let total = v.ncols();
        let mut psi = Array1::<C64>::zeros(total);
        for s in 0..total {
            psi[s] = v[(0, s)];
        }
        psi
    }

    // --- Observables ----------------------------------------------------------

    /// Expectation value of a product of single-site operators,
    /// `⟨ψ| Π_k O_k |ψ⟩ / ⟨ψ|ψ⟩`.
    ///
    /// `ops` is a list of `(site, operator)` pairs with strictly increasing,
    /// distinct sites. Each operator is a d×d matrix indexed as
    /// `op[(s_bra, s_ket)] = ⟨s_bra|O|s_ket⟩`.
    ///
    /// Complexity: O(N·χ³·d + N·χ²·d²).
    pub fn expectation_ops(&self, ops: &[(usize, &Array2<C64>)]) -> Result<C64> {
        let d = self.phys_dim;
        for window in ops.windows(2) {
            if window[1].0 <= window[0].0 {
                return Err(QuantaError::InvalidState(
                    "expectation_ops: sites must be strictly increasing".into(),
                ));
            }
        }
        for &(site, op) in ops {
            if site >= self.n_sites {
                return Err(QuantaError::IndexOutOfBounds {
                    index: site,
                    size: self.n_sites,
                });
            }
            if op.dim() != (d, d) {
                return Err(QuantaError::DimensionMessage(format!(
                    "expectation_ops: operator at site {} has shape {:?}, expected ({}, {})",
                    site,
                    op.dim(),
                    d,
                    d
                )));
            }
        }

        let mut env = Array2::<C64>::eye(1); // [bra bond, ket bond]
        let mut op_iter = ops.iter().peekable();

        for (i, t) in self.tensors.iter().enumerate() {
            let (chi_l, _, chi_r) = t.dim();
            let op = match op_iter.peek() {
                Some(&&(site, op)) if site == i => {
                    op_iter.next();
                    Some(op)
                }
                _ => None,
            };

            let mut new_env = Array2::<C64>::zeros((chi_r, chi_r));
            for a in 0..chi_l {
                for ap in 0..chi_l {
                    let e = env[(a, ap)];
                    if e == C64::new(0.0, 0.0) {
                        continue;
                    }
                    for b in 0..chi_r {
                        for bp in 0..chi_r {
                            let mut s_acc = C64::new(0.0, 0.0);
                            match op {
                                Some(o) => {
                                    for s in 0..d {
                                        for sp in 0..d {
                                            s_acc +=
                                                t[(a, s, b)].conj() * o[(s, sp)] * t[(ap, sp, bp)];
                                        }
                                    }
                                }
                                None => {
                                    for s in 0..d {
                                        s_acc += t[(a, s, b)].conj() * t[(ap, s, bp)];
                                    }
                                }
                            }
                            new_env[(b, bp)] += e * s_acc;
                        }
                    }
                }
            }
            env = new_env;
        }

        let norm_sq = self.norm_sq();
        if norm_sq == 0.0 {
            return Err(QuantaError::InvalidState(
                "expectation_ops: state has zero norm".into(),
            ));
        }
        Ok(env[(0, 0)] / norm_sq)
    }

    /// Normalized single-site expectation value `⟨ψ|O_i|ψ⟩ / ⟨ψ|ψ⟩`.
    pub fn expectation_single_site(&self, site: usize, op: &Array2<C64>) -> Result<C64> {
        self.expectation_ops(&[(site, op)])
    }

    /// Normalized two-point correlator `⟨ψ|A_i B_j|ψ⟩ / ⟨ψ|ψ⟩` with i < j.
    pub fn correlation(
        &self,
        site_a: usize,
        op_a: &Array2<C64>,
        site_b: usize,
        op_b: &Array2<C64>,
    ) -> Result<C64> {
        self.expectation_ops(&[(site_a, op_a), (site_b, op_b)])
    }

    /// Schmidt values across the bond between sites `bond−1` and `bond`
    /// (so `bond` ∈ 1..n_sites), normalized so Σ s² = 1.
    ///
    /// Brings the MPS into mixed-canonical form (gauge change only; the
    /// physical state is unchanged).
    pub fn schmidt_values(&mut self, bond: usize) -> Result<Vec<f64>> {
        if bond == 0 || bond >= self.n_sites {
            return Err(QuantaError::InvalidState(format!(
                "schmidt_values: bond must be in 1..{}, got {}",
                self.n_sites, bond
            )));
        }
        let center = bond - 1;
        self.mixed_canonical(center)?;

        // SVD of the center tensor [chi_l·d, chi_r]: with isometries on both
        // sides, its singular values are the Schmidt coefficients of the cut.
        let (chi_l, d, chi_r) = self.tensors[center].dim();
        let mut m = Array2::<C64>::zeros((chi_l * d, chi_r));
        for a in 0..chi_l {
            for s in 0..d {
                for b in 0..chi_r {
                    m[(a * d + s, b)] = self.tensors[center][(a, s, b)];
                }
            }
        }
        let svd = quantars_linalg::svd(&m)?;
        let total: f64 = svd.s.iter().map(|&v| v * v).sum();
        if total == 0.0 {
            return Err(QuantaError::InvalidState(
                "schmidt_values: state has zero norm".into(),
            ));
        }
        let inv = total.sqrt();
        Ok(svd.s.iter().map(|&v| v / inv).collect())
    }

    /// Von Neumann entanglement entropy S = −Σ s² ln s² across the bond
    /// between sites `bond−1` and `bond`.
    ///
    /// For a product state S = 0; for a maximally entangled qubit pair
    /// S = ln 2. Expected precision: limited by the Schmidt values kept in
    /// the MPS (exact within the manifold).
    pub fn entanglement_entropy(&mut self, bond: usize) -> Result<f64> {
        let schmidt = self.schmidt_values(bond)?;
        Ok(schmidt
            .iter()
            .filter(|&&s| s > 1e-15)
            .map(|&s| {
                let p = s * s;
                -p * p.ln()
            })
            .sum())
    }

    /// Construct an MPS from a state vector by sequential SVD decomposition.
    pub fn from_state_vector(
        psi: &Array1<C64>,
        n_sites: usize,
        phys_dim: usize,
        max_bond: usize,
    ) -> Result<Self> {
        let expected = phys_dim.pow(n_sites as u32);
        if psi.len() != expected {
            return Err(QuantaError::DimensionMessage(format!(
                "from_state_vector: psi length {} != phys_dim^n_sites = {}",
                psi.len(),
                expected
            )));
        }

        let mut tensors: Vec<Array3<C64>> = Vec::with_capacity(n_sites);
        // Working matrix: rows = current left bond, cols = remaining physical dims
        let d = phys_dim;
        // Initially: psi as row vector [1, d^N].
        let total = psi.len();
        let mut mat = Array2::<C64>::zeros((1, total));
        for i in 0..total {
            mat[(0, i)] = psi[i];
        }

        let mut chi_l = 1usize;
        for i in 0..n_sites - 1 {
            let phys_rest = d.pow((n_sites - i) as u32);
            let phys_this = d;
            let phys_next = phys_rest / phys_this;
            // Reshape mat [chi_l, phys_this * phys_next] → [chi_l * phys_this, phys_next]
            let rows = chi_l * phys_this;
            let cols = phys_next;
            let mut m = Array2::<C64>::zeros((rows, cols));
            for a in 0..chi_l {
                for s in 0..phys_this {
                    for r in 0..phys_next {
                        m[(a * phys_this + s, r)] = mat[(a, s * phys_next + r)];
                    }
                }
            }

            let svd_res = quantars_linalg::truncated_svd(&m, max_bond)?;
            let k = svd_res.s.len();

            // Site tensor A[i]: [chi_l, d, k]
            let u = &svd_res.u; // [chi_l*d, k]
            let mut site_t = Array3::<C64>::zeros((chi_l, phys_this, k));
            for a in 0..chi_l {
                for s in 0..phys_this {
                    for b in 0..k {
                        site_t[(a, s, b)] = u[(a * phys_this + s, b)];
                    }
                }
            }
            tensors.push(site_t);

            // Prepare for next site: mat = diag(s) * Vh  [k, phys_next]
            let vh = &svd_res.vh; // [k, cols]
            let mut new_mat = Array2::<C64>::zeros((k, cols));
            for c in 0..k {
                let sc = C64::new(svd_res.s[c], 0.0);
                for r in 0..cols {
                    new_mat[(c, r)] = sc * vh[(c, r)];
                }
            }
            mat = new_mat;
            chi_l = k;
        }

        // Last site: mat has shape [chi_l, d], make it [chi_l, d, 1].
        let last_d = mat.ncols();
        if last_d != d {
            return Err(QuantaError::DimensionMessage(format!(
                "from_state_vector: last site dim {} != phys_dim {}",
                last_d, d
            )));
        }
        let mut last_t = Array3::<C64>::zeros((chi_l, d, 1));
        for a in 0..chi_l {
            for s in 0..d {
                last_t[(a, s, 0)] = mat[(a, s)];
            }
        }
        tensors.push(last_t);

        Ok(Mps {
            n_sites,
            phys_dim,
            tensors,
        })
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
    fn test_product_state_norm() {
        // |0> state on each of 3 qubits.
        let s0 = Array1::from(vec![c(1.0, 0.0), c(0.0, 0.0)]);
        let states = vec![s0.clone(), s0.clone(), s0.clone()];
        let mps = Mps::product_state(&states);
        let n2 = mps.norm_sq();
        assert!((n2 - 1.0).abs() < 1e-12, "norm_sq should be 1, got {}", n2);
    }

    #[test]
    fn test_product_state_overlap() {
        let s0 = Array1::from(vec![c(1.0, 0.0), c(0.0, 0.0)]);
        let s1 = Array1::from(vec![c(0.0, 0.0), c(1.0, 0.0)]);
        let mps0 = Mps::product_state(&[s0.clone(), s0.clone()]);
        let mps1 = Mps::product_state(&[s1.clone(), s1.clone()]);
        let ov = mps0.overlap(&mps1).unwrap();
        assert!(
            ov.norm() < 1e-12,
            "orthogonal states should have zero overlap"
        );
        let ov_self = mps0.overlap(&mps0).unwrap();
        assert!((ov_self.re - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_to_state_vector_product() {
        // |01> = [0,1,0,0]
        let s0 = Array1::from(vec![c(1.0, 0.0), c(0.0, 0.0)]);
        let s1 = Array1::from(vec![c(0.0, 0.0), c(1.0, 0.0)]);
        let mps = Mps::product_state(&[s0, s1]);
        let psi = mps.to_state_vector();
        assert_eq!(psi.len(), 4);
        assert!((psi[0].norm()).abs() < 1e-12);
        assert!((psi[1].re - 1.0).abs() < 1e-12);
        assert!((psi[2].norm()).abs() < 1e-12);
        assert!((psi[3].norm()).abs() < 1e-12);
    }

    #[test]
    fn test_from_state_vector_roundtrip() {
        // Build a simple 2-qubit state and check roundtrip.
        let psi = Array1::from(vec![c(0.5, 0.0), c(0.5, 0.0), c(0.5, 0.0), c(0.5, 0.0)]);
        let mps = Mps::from_state_vector(&psi, 2, 2, 4).unwrap();
        let psi2 = mps.to_state_vector();
        for (a, b) in psi.iter().zip(psi2.iter()) {
            assert!((a.re - b.re).abs() < 1e-10, "re diff: {} {}", a.re, b.re);
            assert!((a.im - b.im).abs() < 1e-10);
        }
    }

    #[test]
    fn test_observables_product_state() {
        // |00>: <Z_0> = 1, <Z_0 Z_1> = 1, entropy = 0 at the middle bond.
        let s0 = Array1::from(vec![c(1.0, 0.0), c(0.0, 0.0)]);
        let mut mps = Mps::product_state(&[s0.clone(), s0.clone()]);

        let z = ndarray::array![[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(-1.0, 0.0)]];

        let z0 = mps.expectation_single_site(0, &z).unwrap();
        assert!((z0.re - 1.0).abs() < 1e-12 && z0.im.abs() < 1e-12);

        let zz = mps.correlation(0, &z, 1, &z).unwrap();
        assert!((zz.re - 1.0).abs() < 1e-12);

        let entropy = mps.entanglement_entropy(1).unwrap();
        assert!(entropy.abs() < 1e-12, "product state entropy = {}", entropy);
    }

    #[test]
    fn test_observables_bell_state() {
        // |Bell> = (|00> + |11>)/sqrt(2): <Z_0> = 0, <Z_0 Z_1> = 1, S = ln 2.
        let inv = 1.0 / 2f64.sqrt();
        let psi = Array1::from(vec![c(inv, 0.0), c(0.0, 0.0), c(0.0, 0.0), c(inv, 0.0)]);
        let mut mps = Mps::from_state_vector(&psi, 2, 2, 4).unwrap();

        let z = ndarray::array![[c(1.0, 0.0), c(0.0, 0.0)], [c(0.0, 0.0), c(-1.0, 0.0)]];

        let z0 = mps.expectation_single_site(0, &z).unwrap();
        assert!(z0.norm() < 1e-12, "<Z_0> on Bell should be 0, got {}", z0);

        let zz = mps.correlation(0, &z, 1, &z).unwrap();
        assert!((zz.re - 1.0).abs() < 1e-12, "<Z_0 Z_1> = {}", zz.re);

        let entropy = mps.entanglement_entropy(1).unwrap();
        assert!(
            (entropy - 2f64.ln()).abs() < 1e-10,
            "Bell entropy = {}, expected ln 2 = {}",
            entropy,
            2f64.ln()
        );

        let schmidt = mps.schmidt_values(1).unwrap();
        assert_eq!(schmidt.len(), 2);
        assert!((schmidt[0] - inv).abs() < 1e-10);
        assert!((schmidt[1] - inv).abs() < 1e-10);
    }

    #[test]
    fn test_canonicalize_left() {
        let mut rng = rand::rng();
        let mut mps = Mps::random(4, 2, 4, &mut rng);
        let n2_before = mps.norm_sq();
        mps.canonicalize_left(3).unwrap();
        let n2_after = mps.norm_sq();
        assert!(
            (n2_before - n2_after).abs() / n2_before.max(1e-12) < 1e-6,
            "norm should be preserved by canonicalization: {} vs {}",
            n2_before,
            n2_after
        );
    }
}
