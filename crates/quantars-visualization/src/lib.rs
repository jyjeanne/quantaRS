//! # quantars-visualization
//!
//! Visualization utilities for quantum states and tensor networks.
//!
//! Two layers, both dependency-free:
//! - **Data extraction**: [`bloch_coordinates`], [`entanglement_profile`],
//!   [`schmidt_spectrum`] turn QuantaRS states into plain numbers.
//! - **Renderers**: self-contained SVG ([`render_bloch_svg`],
//!   [`render_entanglement_svg`]) for notebooks/web pages, and ASCII
//!   sparklines ([`sparkline`]) for the terminal.

use quantars_core::{Ket, QuantaError, Result};
use quantars_tensor::Mps;

// ---------------------------------------------------------------------------
// Data extraction
// ---------------------------------------------------------------------------

/// Bloch-sphere coordinates (⟨X⟩, ⟨Y⟩, ⟨Z⟩) of a single-qubit pure state.
///
/// For |ψ⟩ = α|0⟩ + β|1⟩: x = 2·Re(α*·β), y = 2·Im(α*·β), z = |α|² − |β|².
/// The state is normalized internally; ‖(x,y,z)‖ = 1 for pure states.
pub fn bloch_coordinates(ket: &Ket) -> Result<(f64, f64, f64)> {
    if ket.dim() != 2 {
        return Err(QuantaError::DimensionMismatch {
            expected: 2,
            got: ket.dim(),
        });
    }
    let norm_sq = ket.norm_sq();
    if norm_sq == 0.0 {
        return Err(QuantaError::InvalidState(
            "bloch_coordinates: zero state".into(),
        ));
    }
    let a = ket.data()[0];
    let b = ket.data()[1];
    let cross = a.conj() * b;
    Ok((
        2.0 * cross.re / norm_sq,
        2.0 * cross.im / norm_sq,
        (a.norm_sqr() - b.norm_sqr()) / norm_sq,
    ))
}

/// Von Neumann entanglement entropy at every internal bond of an MPS
/// (length `n_sites − 1`, entry `i` = entropy across bond `i+1`).
///
/// Canonicalizes the MPS in place (gauge change only).
pub fn entanglement_profile(mps: &mut Mps) -> Result<Vec<f64>> {
    (1..mps.n_sites())
        .map(|bond| mps.entanglement_entropy(bond))
        .collect()
}

/// Normalized Schmidt values across one bond (descending, Σ s² = 1).
pub fn schmidt_spectrum(mps: &mut Mps, bond: usize) -> Result<Vec<f64>> {
    mps.schmidt_values(bond)
}

// ---------------------------------------------------------------------------
// SVG renderers
// ---------------------------------------------------------------------------

/// Render a Bloch sphere with the state vector as a standalone SVG document.
///
/// Orthographic projection: the y axis points into the screen (foreshortened
/// onto the diagonal), x to the right, z up.
pub fn render_bloch_svg(x: f64, y: f64, z: f64) -> String {
    let size = 300.0;
    let c = size / 2.0;
    let r = size * 0.4;

    // Project (x, y, z) → screen. y contributes a diagonal offset.
    let px = c + r * (x + 0.35 * y) / (1.0 + 0.35f64.powi(2)).sqrt();
    let py = c - r * (z - 0.35 * y) / (1.0 + 0.35f64.powi(2)).sqrt();

    format!(
        concat!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 {s} {s}">"##,
            r##"<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="#888" stroke-width="1.5"/>"##,
            r##"<ellipse cx="{c}" cy="{c}" rx="{r}" ry="{re}" fill="none" stroke="#bbb" stroke-width="1" stroke-dasharray="4 3"/>"##,
            r##"<line x1="{c}" y1="{top}" x2="{c}" y2="{bot}" stroke="#ccc" stroke-width="1"/>"##,
            r##"<line x1="{left}" y1="{c}" x2="{right}" y2="{c}" stroke="#ccc" stroke-width="1"/>"##,
            r##"<text x="{c}" y="{ztext}" font-size="12" text-anchor="middle" fill="#555">|0&#x27E9;</text>"##,
            r##"<text x="{c}" y="{zbtext}" font-size="12" text-anchor="middle" fill="#555">|1&#x27E9;</text>"##,
            r##"<line x1="{c}" y1="{c}" x2="{px:.2}" y2="{py:.2}" stroke="#d22" stroke-width="2.5"/>"##,
            r##"<circle cx="{px:.2}" cy="{py:.2}" r="5" fill="#d22"/>"##,
            r##"</svg>"##
        ),
        s = size,
        c = c,
        r = r,
        re = r * 0.3,
        top = c - r,
        bot = c + r,
        left = c - r,
        right = c + r,
        ztext = c - r - 6.0,
        zbtext = c + r + 14.0,
        px = px,
        py = py,
    )
}

/// Render an entanglement-entropy bond profile as a standalone SVG bar chart.
pub fn render_entanglement_svg(entropies: &[f64]) -> String {
    let n = entropies.len();
    if n == 0 {
        return r##"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>"##.to_string();
    }
    let (w, h, pad) = (40.0 * n as f64 + 40.0, 220.0, 20.0);
    let max_s = entropies.iter().cloned().fold(2f64.ln(), f64::max);

    let mut bars = String::new();
    for (i, &s) in entropies.iter().enumerate() {
        let bar_h = (s / max_s).max(0.0) * (h - 2.0 * pad);
        let bx = pad + 40.0 * i as f64 + 5.0;
        let by = h - pad - bar_h;
        bars.push_str(&format!(
            concat!(
                r##"<rect x="{x:.1}" y="{y:.1}" width="30" height="{bh:.1}" fill="#3b7dd8"/>"##,
                r##"<text x="{tx:.1}" y="{ty:.1}" font-size="10" text-anchor="middle" fill="#444">{label}</text>"##
            ),
            x = bx,
            y = by,
            bh = bar_h,
            tx = bx + 15.0,
            ty = h - pad + 12.0,
            label = i + 1,
        ));
    }

    format!(
        concat!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">"##,
            r##"<line x1="{pad}" y1="{base}" x2="{wp}" y2="{base}" stroke="#444" stroke-width="1"/>"##,
            "{bars}",
            r##"<text x="{pad}" y="12" font-size="11" fill="#444">S(bond), max = {max:.3}</text>"##,
            r##"</svg>"##
        ),
        w = w,
        h = h,
        pad = pad,
        base = h - pad,
        wp = w - pad,
        bars = bars,
        max = max_s,
    )
}

// ---------------------------------------------------------------------------
// Terminal renderers
// ---------------------------------------------------------------------------

/// Render values as a Unicode sparkline (e.g. `▁▂▄▆█`), normalized to the
/// data range. Non-finite values render as a space.
pub fn sparkline(values: &[f64]) -> String {
    const TICKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let finite: Vec<f64> = values.iter().cloned().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return String::new();
    }
    let min = finite.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = finite.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = (max - min).max(1e-300);

    values
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                ' '
            } else {
                let idx = (((v - min) / span) * 7.0).round() as usize;
                TICKS[idx.min(7)]
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use quantars_core::C64;

    #[test]
    fn test_bloch_coordinates_cardinal_states() {
        // |0⟩ → (0, 0, 1)
        let (x, y, z) = bloch_coordinates(&Ket::basis(2, 0)).unwrap();
        assert!(x.abs() < 1e-12 && y.abs() < 1e-12 && (z - 1.0).abs() < 1e-12);

        // |+⟩ → (1, 0, 0)
        let inv = 1.0 / 2f64.sqrt();
        let plus = Ket::from_vec(vec![C64::new(inv, 0.0), C64::new(inv, 0.0)]).unwrap();
        let (x, y, z) = bloch_coordinates(&plus).unwrap();
        assert!((x - 1.0).abs() < 1e-12 && y.abs() < 1e-12 && z.abs() < 1e-12);

        // (|0⟩ + i|1⟩)/√2 → (0, 1, 0)
        let plus_i = Ket::from_vec(vec![C64::new(inv, 0.0), C64::new(0.0, inv)]).unwrap();
        let (x, y, z) = bloch_coordinates(&plus_i).unwrap();
        assert!(x.abs() < 1e-12 && (y - 1.0).abs() < 1e-12 && z.abs() < 1e-12);

        // Un-normalized input is handled.
        let big = Ket::from_vec(vec![C64::new(3.0, 0.0), C64::new(0.0, 0.0)]).unwrap();
        let (_, _, z) = bloch_coordinates(&big).unwrap();
        assert!((z - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_entanglement_profile_bell_pair() {
        // |Bell⟩ ⊗ |0⟩: bond 1 maximally entangled, bond 2 product.
        let inv = 1.0 / 2f64.sqrt();
        let mut psi = Array1::<C64>::zeros(8);
        psi[0] = C64::new(inv, 0.0); // |000⟩
        psi[6] = C64::new(inv, 0.0); // |110⟩
        let mut mps = Mps::from_state_vector(&psi, 3, 2, 8).unwrap();

        let profile = entanglement_profile(&mut mps).unwrap();
        assert_eq!(profile.len(), 2);
        assert!(
            (profile[0] - 2f64.ln()).abs() < 1e-10,
            "S₁ = {}",
            profile[0]
        );
        assert!(profile[1].abs() < 1e-10, "S₂ = {}", profile[1]);

        let schmidt = schmidt_spectrum(&mut mps, 1).unwrap();
        assert_eq!(schmidt.len(), 2);
        assert!((schmidt[0] - inv).abs() < 1e-10);
    }

    #[test]
    fn test_svg_renderers_produce_valid_fragments() {
        let svg = render_bloch_svg(1.0, 0.0, 0.0);
        assert!(svg.starts_with("<svg"));
        assert!(svg.ends_with("</svg>"));
        assert!(svg.contains("circle"));

        let svg = render_entanglement_svg(&[0.1, 0.5, 0.69, 0.3]);
        assert!(svg.starts_with("<svg"));
        assert!(svg.matches("<rect").count() == 4);

        let empty = render_entanglement_svg(&[]);
        assert!(empty.starts_with("<svg"));
    }

    #[test]
    fn test_sparkline() {
        let s = sparkline(&[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(s.chars().count(), 5);
        assert!(s.starts_with('▁'));
        assert!(s.ends_with('█'));
        assert_eq!(sparkline(&[]), "");
        // Constant data does not panic.
        assert_eq!(sparkline(&[2.0, 2.0]).chars().count(), 2);
    }
}
