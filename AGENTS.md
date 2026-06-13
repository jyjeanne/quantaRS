# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Status

v0.1 MVP plus most of the v0.5 roadmap is implemented:

- `quantars-core`, `quantars-linalg`, `quantars-tensor`, `quantars-manybody`: DMRG, TEBD, and two-site TDVP, all validated against exact diagonalization / exact dense evolution.
- `quantars-linalg` also provides `krylov_expv` (Lanczos `exp(c·H)·v` propagator).
- `quantars-tensor` MPS observables: `expectation_single_site`, `correlation`, `schmidt_values`, `entanglement_entropy`.
- `quantars-open-system`: Lindblad master equation (dense RK4) and MCWF quantum trajectories (serial `mcwf` + rayon-parallel `mcwf_parallel`, deterministic per seed), validated against analytic decay and each other.
- `quantars-gpu`: wgpu (WebGPU) prototype — `GpuContext`/`GpuBackend` with complex matmul, matvec, and batched matmul kernels on GPU (f32 precision, ~1e-6 relative); SVD/eigh delegate to CPU. Tests self-skip when no adapter exists.
- `quantars-distributed`: `LocalCluster` (rayon work pool) and `tcp::RemoteCluster`/`tcp::WorkerServer` (multi-process/multi-node TCP transport, length-prefixed JSON protocol) — both expose the same MPI-shaped collectives (`scatter_map`, `map_reduce`), deterministic results.
- `quantars-python`: working PyO3 bindings (module name `quantars`: `Ising1D`, `HeisenbergXXZ`, `GroundState` with DMRG/TDVP/observables). Feature-gated: default build needs no Python; build with `--features python`; wheel via `maturin` (`pyproject.toml` in the crate).
- `quantars-wasm`: wasm-bindgen demos (`QubitState` Bloch sphere, `WavePacket1D`, `IsingQuenchDemo` live TEBD quench); compiles for `wasm32-unknown-unknown` and natively (physics unit-tested natively).
- `quantars-visualization`: Bloch coordinates, entanglement profiles, Schmidt spectra + dependency-free SVG renderers and terminal sparklines.

The full technical spec is in `QuantaRS_Full_Technical_Specification-1.md`.

## Build Notes

- `cargo check -p quantars-python --features python` requires a local Python ≥ 3.9 (pyo3 abi3). The plain workspace build compiles the crate as an empty stub.
- To smoke-test the Python module on Windows: build with `--features python --release`, copy `target/release/quantars.dll` to a directory as `quantars.pyd`, set `PYTHONPATH` to it, and `import quantars`.
- `quantars-gpu` pins `wgpu = "24"`; its tests print a skip message and pass when no GPU adapter is present.
- Wasm builds need `rustup target add wasm32-unknown-unknown`; `.cargo/config.toml` sets the `getrandom_backend="wasm_js"` cfg that the rand→getrandom chain requires on that target. Check with `cargo check -p quantars-wasm --target wasm32-unknown-unknown`.
- SVG strings in `quantars-visualization` use `r##"…"##` raw strings because hex colors (`"#888"`) contain the `"#` sequence that terminates a single-hash raw string.

## Implementation Conventions (established in code)

- Scalar type: `C64 = num_complex::Complex<f64>` (defined in `quantars-core/src/scalar.rs`).
- MPS site tensors: `Array3<C64>` shaped `[chi_L, d, chi_R]`; boundary bonds have dimension 1.
- MPO site tensors: `Array4<C64>` shaped `[chi_L, chi_R, d_in, d_out]`; in contractions the ket couples to `d_in` (index 2), the bra to `d_out` (index 3).
- DMRG environment tensors: `Array3<C64>` shaped `[bra bond, MPO bond, ket bond]`.
- TEBD gates: `Array4<C64>` shaped `[s1_out, s2_out, s1_in, s2_in]`.
- The SVD (`quantars-linalg::svd`) is one-sided Jacobi and **rank-revealing**: it may return fewer than `min(m, n)` singular triplets (noise below `s_max * 1e-14` is dropped). Never assume `k == min(m, n)`.
- The `Observable` trait was renamed `QuantumObservable` to avoid colliding with the planned `Observable<T>` struct.
- Single-site operators passed to MPS observables are `Array2<C64>` indexed `op[(s_bra, s_ket)] = ⟨s_bra|O|s_ket⟩`.
- `DensityMatrix::unchecked` skips Hermiticity/PSD validation — reserved for integrator internals (RK4 states carry O(dt⁴) positivity violations).
- Collapse operators in `LindbladProblem` absorb their rates: pass `√γ·L`, not `L`.

## Project Overview

QuantaRS is a research-grade quantum physics simulation framework in Rust (Edition 2024), targeting computational quantum mechanics, many-body systems, tensor networks, and HPC. It is **not** a quantum computing framework — it simulates quantum physics (analogous to QuTiP, ITensor, TeNPy).

## Build & Test Commands

```sh
# Build entire workspace
cargo build

# Build with optimizations (required for benchmarks / physics correctness checks)
cargo build --release

# Run all tests
cargo test --workspace

# Run tests for a specific crate
cargo test -p quantars-core

# Run a single test by name
cargo test -p quantars-core test_name

# Run benchmarks
cargo bench -p quantars-core

# Lint
cargo clippy --workspace -- -D warnings

# Format
cargo fmt --all

# Check without compiling
cargo check --workspace
```

## Workspace Architecture

```
quantars/
├── crates/
│   ├── quantars-core/        # Ket, Bra, Operator, DensityMatrix, Hamiltonian — foundational types & traits
│   ├── quantars-linalg/      # Dense/sparse linear algebra, backend abstraction (MatrixBackend trait)
│   ├── quantars-tensor/      # Tensor<T, RANK>, contraction, decomposition, SIMD-friendly layouts
│   ├── quantars-manybody/    # Model library: Ising1D, HeisenbergXXZ, Hubbard, BoseHubbard
│   ├── quantars-open-system/ # Lindblad master equation, quantum trajectories (MCWF)
│   ├── quantars-gpu/         # Unified GPU layer: CUDA, ROCm, Metal, Vulkan, WebGPU
│   ├── quantars-distributed/ # MPI + Tokio + Rayon HPC layer, distributed tensor contractions
│   ├── quantars-python/      # PyO3 Python bindings — Python is the interface, Rust is the engine
│   ├── quantars-wasm/        # WebAssembly bindings for educational/visualization tools
│   └── quantars-visualization/ # Bloch sphere, wave packet, entanglement viewers
├── benchmarks/               # criterion benchmarks
├── examples/
├── docs/
└── tests/                    # integration tests
```

## Dependency Direction

```
quantars-python / quantars-wasm
        ↓
quantars-manybody / quantars-open-system
        ↓
quantars-tensor / quantars-linalg
        ↓
quantars-core
```

`quantars-gpu` and `quantars-distributed` are orthogonal acceleration layers that plug in via the `MatrixBackend` trait in `quantars-linalg`.

## Key Abstractions

- **`MatrixBackend` trait** (`quantars-linalg`): all numerical backends (CPU BLAS, GPU, distributed) implement this; keeps physics code backend-agnostic.
- **`QuantumState` / `Evolvable` / `Observable` traits** (`quantars-core`): the core physics contracts that `Ket`, `DensityMatrix`, etc. implement.
- **`Tensor<T, const RANK: usize>`** (`quantars-tensor`): const-generic rank for static dispatch when possible, dynamic fallback when rank is runtime-determined.

## Performance Conventions

- Use `std::simd` for hot tensor/matrix loops.
- Use `rayon` for parallelism over DMRG sweeps, Monte Carlo sampling, and observable evaluation.
- Prefer `SmallVec`, `Arc`, and `Cow` to reduce heap allocations; share tensors via `Arc<Tensor>` rather than cloning.
- Public APIs must be safe Rust; `unsafe` is permitted only inside backend implementations with documented invariants.

## Documentation Standard

Every public API must include in its doc comment:
1. Mathematical description (with LaTeX if meaningful)
2. Complexity analysis
3. Runnable example
4. Literature references
5. Expected numerical precision / error bounds

## Numerical Validation

Implementations must be validated against QuTiP, ITensor, TeNPy, or SciPy. Reference test cases: 1D Ising chain, XXZ model, Hubbard model, Lindblad cavity system.
