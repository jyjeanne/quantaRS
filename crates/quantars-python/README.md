# quantars (Python bindings)

Python interface to the QuantaRS quantum physics framework.
*Python is the interface, Rust is the engine.*

## Build

```sh
pip install maturin
cd crates/quantars-python
maturin develop --release          # build + install into the active venv
```

## Usage

```python
import quantars

# Transverse-field Ising chain: H = -J Σ Z_i Z_{i+1} - h Σ X_i
model = quantars.Ising1D(20, j=1.0, h=0.5)
ground = model.dmrg(chi_max=32, n_sweeps=10)

print(ground.energy)                     # ground-state energy
print(ground.entanglement_entropy(10))   # mid-chain entropy
print(ground.correlation_zz(0, 10))      # <Z_0 Z_10>

# Real-time quench dynamics via two-site TDVP
z_profile = model.tdvp_quench_z(t_final=1.0, dt=0.02, chi_max=32)

# Heisenberg / XXZ
xxz = quantars.HeisenbergXXZ(16, jxy=1.0, jz=0.5, h=0.0)
print(xxz.dmrg(chi_max=48).energy)
```
