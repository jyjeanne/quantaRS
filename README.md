<div align="center">

# ⚛️ QuantaRS

**Research-Grade Quantum Physics, Tensor Networks and HPC in Rust**

*"Safe, Fast and Scalable Quantum Physics."*

![Rust](https://img.shields.io/badge/rust-edition%202024-orange?logo=rust)
![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)
![Tests](https://img.shields.io/badge/tests-69%20passing-brightgreen)
![Python](https://img.shields.io/badge/python-%E2%89%A5%203.9-3776AB?logo=python&logoColor=white)
![WebAssembly](https://img.shields.io/badge/wasm-supported-654FF0?logo=webassembly&logoColor=white)

</div>

---

QuantaRS is an open-source scientific computing framework dedicated to **computational quantum physics** — a modern Rust alternative to QuTiP, ITensor and TeNPy.

Unlike quantum-*computing* frameworks, QuantaRS simulates quantum *physics*:

- 🧲 **Quantum many-body systems** — Ising, Heisenberg/XXZ model library
- 🕸️ **Tensor networks** — MPS/MPO with DMRG, TEBD, and TDVP
- 🌡️ **Open quantum systems** — Lindblad master equation, quantum trajectories (MCWF)
- ⚡ **HPC building blocks** — GPU kernels (wgpu), parallel and multi-node execution
- 🐍 **Python bindings** — *Python is the interface, Rust is the engine*
- 🌐 **WebAssembly** — interactive physics demos in the browser

Every algorithm is validated against exact diagonalization, analytic results, or an independent solver — the test suite *is* the validation suite.

---

## 💡 Why QuantaRS?

The established tools are excellent — QuTiP for open systems, ITensor and TeNPy for tensor networks. QuantaRS brings their physics to a different engineering point:

### 🛡️ Memory safety without a performance tax
Tensor-network codes juggle large buffers, views, and reshapes — the classic
breeding ground for C++ segfaults and silent aliasing bugs. QuantaRS is
**safe Rust end to end** in its public API: whole bug classes (use-after-free,
data races, out-of-bounds) are compile-time errors, while zero-cost
abstractions keep the inner loops tight. `unsafe` is reserved for backend
internals with documented invariants.

### 🧵 Fearless, *deterministic* parallelism
Parallel Monte Carlo in most frameworks gives a different answer on every
run. QuantaRS pins one RNG stream per trajectory/task, so `mcwf_parallel`
and `LocalCluster` return **bit-for-bit identical results** for a given seed —
on 2 cores or 64. Reproducibility is a feature of the architecture, not a
debugging afterthought.

### 📦 One language from laptop to cluster to browser
The same crate graph compiles to a native binary, a Python wheel, a wasm
module, and a TCP worker. No Python↔C++ split, no FFI glue to maintain, no
"works in the notebook, dies on the cluster". `cargo build` is the entire
installation story — no BLAS/LAPACK system-dependency hunt.

### 🎯 Validated numerics by construction
Every solver ships with tests against exact diagonalization or analytic
results (see the [validation table](#-validation)). The linear algebra is
chosen for robustness where it matters: the SVD is **one-sided Jacobi and
rank-revealing** — small Schmidt values come out accurate instead of being
noise-amplified, which is precisely what MPS truncation depends on.

### 🖥️ Portable acceleration
The GPU layer is built on WebGPU: **one** kernel implementation runs on
NVIDIA, AMD, Intel, and Apple hardware with no vendor toolkit installed.
Physics code talks to the `LinalgBackend` trait, so swapping CPU ↔ GPU ↔
(future) distributed backends requires zero changes to algorithm code.

---

## 🔬 Use Cases

| Scenario | What you'd use | Why it fits |
|---|---|---|
| **Ground-state phase diagrams** | `dmrg` + `LocalCluster::scatter_map` | One DMRG run per coupling value, fanned out over all cores — or over machines with `RemoteCluster` |
| **Quench dynamics & thermalization** | `tebd` / `tdvp` + `entanglement_entropy` | Watch light-cone spreading and entanglement growth after a sudden parameter change |
| **Entanglement structure studies** | `schmidt_values`, `entanglement_profile` | Direct access to the entanglement spectrum at every bond, plus SVG renderers for figures |
| **Qubit decoherence & cavity QED** | `lindblad_evolve`, `mcwf_parallel` | Dense master equation for small systems; trajectories (O(n²) per step, embarrassingly parallel) when the Hilbert space grows |
| **Reproducible Monte Carlo studies** | `mcwf_parallel(.., seed)` | Referee asks you to re-run? Same seed, same numbers, any machine |
| **Teaching & outreach** | `quantars-wasm` demos | Bloch sphere, wave packets, and live entanglement growth running client-side in a web page — no install for students |
| **Python-first research groups** | `quantars` PyO3 module | NumPy-friendly objects in the notebook, Rust speed underneath |
| **Embedding simulation in larger systems** | the crates directly | Optimization loops, ML pipelines, or services that need a quantum solver as a library, not a subprocess |

**A phase diagram in eight lines:**

```rust
use quantars_distributed::LocalCluster;
use quantars_manybody::{dmrg, DmrgConfig, Ising1D};

let cluster = LocalCluster::new(None)?;
let config = DmrgConfig { chi_max: 64, ..Default::default() };
let energies = cluster.scatter_map(50, |i| {
    let h = 0.05 * i as f64;   // sweep the transverse field across h = 1 criticality
    dmrg(&Ising1D::new(48, 1.0, h).to_mpo(), &config).unwrap().energy
});
```

---

## 📦 Workspace at a Glance

| Crate | What it provides |
|---|---|
| `quantars-core` | `Ket`, `Bra`, `Operator`, `DensityMatrix`, `Hamiltonian`, Pauli algebra |
| `quantars-linalg` | Rank-revealing Jacobi SVD, Lanczos eigensolver, Krylov propagator `exp(c·H)·v`, sparse CSR, backend trait |
| `quantars-tensor` | `Mps` / `Mpo`, canonical forms, truncation, entanglement entropy, correlators |
| `quantars-manybody` | `Ising1D`, `HeisenbergXXZ` models + **DMRG**, **TEBD**, **TDVP** |
| `quantars-open-system` | Lindblad RK4 solver, MCWF trajectories (serial + parallel) |
| `quantars-gpu` | wgpu compute kernels: matmul, matvec, batched matmul (Vulkan/DX12/Metal) |
| `quantars-distributed` | `LocalCluster` (rayon) + `RemoteCluster`/`WorkerServer` (TCP multi-node) |
| `quantars-python` | PyO3 bindings — importable `quantars` Python module |
| `quantars-wasm` | Browser demos: Bloch sphere, wave packets, live entanglement growth |
| `quantars-visualization` | Bloch coordinates, entanglement profiles, SVG renderers, sparklines |

**Dependency direction** (acceleration layers plug in via the `LinalgBackend` trait):

```text
quantars-python / quantars-wasm
        ↓
quantars-manybody / quantars-open-system        quantars-gpu ⟍
        ↓                                                     ⟩ LinalgBackend
quantars-tensor / quantars-linalg               quantars-distributed ⟋
        ↓
quantars-core
```

---

## 🚀 Quick Start

```sh
git clone <repo-url> && cd quantaRs
cargo build --release        # release mode matters for physics workloads
cargo test --workspace       # run the full validation suite
cargo run --release -p quantars-manybody --example ising_dmrg
```

```text
Transverse-field Ising chain: N = 8, J = 1, h = 0.5
Ground-state energy:        E0   = -7.640592553590
Energy density:             E0/N = -0.955074069199
Final MPS max bond dim:     16
```

---

## 🧑‍🔬 Usage

### 1. Find a ground state with DMRG

Two-site DMRG variationally minimizes ⟨ψ|H|ψ⟩ over matrix product states,
growing the bond dimension automatically:

```rust
use quantars_manybody::{dmrg, DmrgConfig, Ising1D};

// H = −J Σ Z·Z − h Σ X on 32 sites
let model = Ising1D::new(32, 1.0, 0.5);

let result = dmrg(&model.to_mpo(), &DmrgConfig {
    chi_max: 64,      // maximum bond dimension
    n_sweeps: 10,
    tol: 1e-10,       // stop when the sweep-to-sweep energy change is below this
    ..Default::default()
})?;

println!("E0 = {:.12}", result.energy);
println!("converged in {} sweeps", result.sweeps_done);
```

### 2. Measure the state

```rust
use ndarray::array;
use quantars_core::C64;

let mut psi = result.state;

// Pauli Z as a d×d matrix, indexed op[(s_bra, s_ket)]
let z = array![
    [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
    [C64::new(0.0, 0.0), C64::new(-1.0, 0.0)],
];

let magnetization = psi.expectation_single_site(0, &z)?.re;  // ⟨Z₀⟩
let correlation   = psi.correlation(0, &z, 16, &z)?.re;      // ⟨Z₀ Z₁₆⟩
let entropy       = psi.entanglement_entropy(16)?;           // mid-chain S
let schmidt       = psi.schmidt_values(16)?;                 // entanglement spectrum
```

### 3. Real-time dynamics: TEBD and TDVP

```rust
use quantars_manybody::algorithms::tebd::{tebd, TebdConfig, TebdGates};
use quantars_manybody::{tdvp, TdvpConfig};

// TEBD: Trotterized gates, ideal for nearest-neighbour quenches
let gates = TebdGates::from_ising(&model, 0.02, /* imaginary_time = */ false);
let evolved = tebd(initial_mps, &gates, &TebdConfig {
    dt: 0.02, n_steps: 100, chi_max: 64, tol: 1e-10, imaginary_time: false,
})?;

// TDVP: Krylov exponentials projected on the MPS manifold —
// better energy conservation, works for longer-range MPOs
let evolved = tdvp(initial_mps, &model.to_mpo(), &TdvpConfig {
    dt: 0.02, n_steps: 100, chi_max: 64, ..Default::default()
})?;
```

Imaginary-time TEBD (`imaginary_time: true`) projects onto the ground state —
a useful cross-check against DMRG.

### 4. Open quantum systems

```rust
use quantars_core::{operators::pauli_minus, operators::pauli_x, DensityMatrix, Ket, Operator};
use quantars_open_system::{lindblad_evolve, mcwf_parallel, LindbladConfig, LindbladProblem, McwfConfig};

// Driven, damped qubit: H = Ω·X, decay rate γ (rates are absorbed: pass √γ·L)
let problem = LindbladProblem {
    hamiltonian: pauli_x() * 1.0,
    collapse_ops: vec![pauli_minus() * 0.4f64.sqrt()],
};

// Dense master equation (RK4, O(dt⁴))
let rho0 = DensityMatrix::from_pure(&Ket::basis(2, 0));
let exact = lindblad_evolve(&problem, &rho0, &LindbladConfig {
    dt: 1e-3, n_steps: 1000, store_every: 100,
})?;

// Quantum trajectories, parallel over all cores, deterministic per seed
let mc = mcwf_parallel(&problem, &Ket::basis(2, 0), &[pauli_x()], &McwfConfig {
    dt: 0.002, n_steps: 500, n_trajectories: 5000, record_every: 50,
}, /* seed = */ 42)?;
```

### 5. Scale out: parallel and multi-node

```rust
use quantars_distributed::LocalCluster;

// Shared-memory: a phase diagram, one DMRG run per field value
let cluster = LocalCluster::new(None)?;   // one worker per core
let energies = cluster.scatter_map(50, |i| {
    let h = 0.05 * i as f64;
    dmrg(&Ising1D::new(32, 1.0, h).to_mpo(), &config).unwrap().energy
});
```

```rust
use quantars_distributed::{RemoteCluster, WorkerServer};
use serde_json::{json, Value};

// Multi-node over TCP: run this on each worker machine…
// Handlers return Result<Value, String>; the error string travels back
// to the coordinator verbatim.
let mut server = WorkerServer::new();
server.register("ising_gs", |params: Value| {
    let h = params["h"]
        .as_f64()
        .ok_or_else(|| "missing field: h".to_string())?;

    let model = Ising1D::new(32, 1.0, h);
    let result = dmrg(&model.to_mpo(), &config).map_err(|e| e.to_string())?;

    Ok(json!({ "h": h, "energy": result.energy }))
});
let addr = server.spawn("0.0.0.0:7777")?;   // returns the bound address
println!("worker listening on {addr}");

// …and scatter from the coordinator:
let cluster = RemoteCluster::connect(&worker_addrs)?;
let results = cluster.scatter_map("ising_gs", hs.iter().map(|h| json!({"h": h})).collect())?;
```

### 6. GPU acceleration

```rust
use quantars_gpu::GpuBackend;
use quantars_linalg::LinalgBackend;

let gpu = GpuBackend::new()?;   // errors gracefully on machines without a GPU
println!("running on {}", gpu.adapter_description());

let c = gpu.matmul(&a, &b)?;                    // complex matmul on the GPU
let ys = gpu.context().matmul_batched(&as_, &bs_)?;  // many small products, one dispatch
```

> **Precision note:** WebGPU compute is f32, so GPU results carry ~1e-6
> relative error. The CPU backend stays fully f64; decompositions (SVD,
> eigendecomposition) always run on the CPU today.

---

## 🐍 Python

```sh
pip install maturin
cd crates/quantars-python
maturin develop --release
```

```python
import quantars

model  = quantars.Ising1D(20, j=1.0, h=0.5)
ground = model.dmrg(chi_max=32)

print(ground.energy)                    # ground-state energy
print(ground.entanglement_entropy(10))  # mid-chain entropy
print(ground.correlation_zz(0, 10))     # ⟨Z₀ Z₁₀⟩

# Real-time quench dynamics (two-site TDVP under the hood)
z_profile = model.tdvp_quench_z(t_final=1.0, dt=0.02, chi_max=32)
```

---

## 🌐 Browser (WebAssembly)

```sh
rustup target add wasm32-unknown-unknown
wasm-pack build crates/quantars-wasm --target web
```

```js
import init, { QubitState, IsingQuenchDemo } from "./quantars_wasm.js";
await init();

const q = new QubitState();              // |0⟩
q.apply_h();                             // → |+⟩
console.log(q.bloch_x(), q.bloch_y(), q.bloch_z());   // 1, 0, 0

const demo = new IsingQuenchDemo(12, 1.0, 1.0, 0.05, 32);
demo.step();                             // one Trotter step
plot(demo.magnetization());              // ⟨Z_i⟩ per site
plot(demo.entanglement_entropy_mid());   // watch entanglement grow live
```

---

## ✅ Validation

Scientific correctness is enforced by tests, not promised by docs:

| What | Validated against | Accuracy |
|---|---|---|
| DMRG (Ising, Heisenberg) | exact diagonalization | < 1e-7 |
| TEBD imaginary time | exact ground state | converges |
| TDVP real time | exact `exp(−iHt)\|ψ⟩` | fidelity > 0.9999 |
| Lindblad RK4 | analytic decay `e^{−γt}` | < 1e-8 |
| MCWF trajectories | Lindblad + analytic | within MC error, deterministic per seed |
| Krylov `exp(c·H)·v` | dense spectral decomposition | < 1e-8 |
| GPU kernels | f64 CPU backend | < 1e-4 (f32) |
| Entanglement entropy | Bell state = ln 2, product = 0 | < 1e-10 |

```sh
cargo test --workspace                      # 69 tests
cargo clippy --workspace -- -D warnings     # lint-clean
```

---

## 🗺️ Roadmap

- ✅ **v0.1** — core types, MPS/MPO, DMRG, TEBD, Python bindings
- ✅ **v0.5** — TDVP, Lindblad + MCWF, advanced observables, GPU prototype
- 🚧 **v1.0** — criterion benchmark suite, MPI/gRPC transports behind the existing collective API, f64 GPU (CUDA/ROCm), PEPS / tree tensor networks, stable API

---

## 📐 Conventions (for contributors)

- Scalar type: `C64 = num_complex::Complex<f64>`
- MPS site tensors: `[χ_L, d, χ_R]`; MPO site tensors: `[χ_L, χ_R, d_in, d_out]`
- The SVD is **rank-revealing**: it may return fewer than `min(m, n)` triplets
- Single-site operators: `Array2<C64>` indexed `op[(s_bra, s_ket)] = ⟨s_bra|O|s_ket⟩`
- Collapse operators absorb their rates: pass `√γ·L`
- Every public API documents: math, complexity, example, references, precision

See [`AGENTS.md`](AGENTS.md) for the full development guide and
[`QuantaRS_Full_Technical_Specification-1.md`](docs/QuantaRS_Full_Technical_Specification-1.md)
for the complete technical specification.

---

## 📄 License

Dual-licensed under **MIT** or **Apache-2.0**, at your option.
