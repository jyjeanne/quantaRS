//! # quantars-gpu
//!
//! GPU execution layer prototype for QuantaRS, built on [`wgpu`] (WebGPU).
//!
//! A single `wgpu` implementation covers Vulkan, Direct3D 12, and Metal, so
//! this one prototype runs on NVIDIA, AMD, Intel, and Apple hardware without
//! vendor toolkits. Dedicated CUDA/ROCm backends remain future work for peak
//! performance.
//!
//! ## Kernels (v0.5 prototype)
//!
//! - [`GpuContext::matmul`] — complex matrix product C = A·B
//! - [`GpuContext::matvec`] — complex matrix-vector product y = A·x
//! - [`GpuContext::matmul_batched`] — many same-shaped products in one
//!   dispatch (the access pattern of MPS/MPO tensor contractions)
//!
//! [`GpuBackend`] implements `quantars_linalg::LinalgBackend`; matrix
//! products run on the GPU while decompositions (SVD, eigh) currently
//! delegate to the CPU backend.
//!
//! ## Precision
//!
//! WebGPU compute guarantees only f32 storage, so the GPU path computes in
//! complex-f32 and converts back to `C64`: expect relative error
//! ≈ 1e-6·√k for inner dimension k. Use the CPU backend when full f64
//! precision is required end-to-end.

use ndarray::{Array1, Array2};
use quantars_core::{C64, QuantaError, Result};
use quantars_linalg::{CpuBackend, EighResult, LinalgBackend, SvdResult};
use wgpu::util::DeviceExt;

/// WGSL compute kernels. All entry points share the same bind group layout:
/// binding 0 = dims (uniform), 1 = A, 2 = B/x, 3 = output.
const KERNELS_SHADER: &str = r#"
struct Dims {
    m: u32,
    k: u32,
    n: u32,
    batch: u32,
}

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> b: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> c: array<vec2<f32>>;

fn cmul(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x);
}

@compute @workgroup_size(16, 16)
fn matmul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= dims.m || col >= dims.n) {
        return;
    }
    var acc = vec2<f32>(0.0, 0.0);
    for (var l = 0u; l < dims.k; l = l + 1u) {
        acc = acc + cmul(a[row * dims.k + l], b[l * dims.n + col]);
    }
    c[row * dims.n + col] = acc;
}

@compute @workgroup_size(64)
fn matvec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= dims.m) {
        return;
    }
    var acc = vec2<f32>(0.0, 0.0);
    for (var l = 0u; l < dims.k; l = l + 1u) {
        acc = acc + cmul(a[row * dims.k + l], b[l]);
    }
    c[row] = acc;
}

@compute @workgroup_size(16, 16)
fn matmul_batched(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    let batch = gid.z;
    if (row >= dims.m || col >= dims.n || batch >= dims.batch) {
        return;
    }
    let a_off = batch * dims.m * dims.k;
    let b_off = batch * dims.k * dims.n;
    let c_off = batch * dims.m * dims.n;
    var acc = vec2<f32>(0.0, 0.0);
    for (var l = 0u; l < dims.k; l = l + 1u) {
        acc = acc + cmul(a[a_off + row * dims.k + l], b[b_off + l * dims.n + col]);
    }
    c[c_off + row * dims.n + col] = acc;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    m: u32,
    k: u32,
    n: u32,
    batch: u32,
}

fn to_f32_interleaved(values: impl Iterator<Item = C64>) -> Vec<[f32; 2]> {
    values.map(|z| [z.re as f32, z.im as f32]).collect()
}

/// Handle to a GPU device with the QuantaRS compute pipelines compiled.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    matmul_pipeline: wgpu::ComputePipeline,
    matvec_pipeline: wgpu::ComputePipeline,
    batched_pipeline: wgpu::ComputePipeline,
    adapter_info: wgpu::AdapterInfo,
}

impl GpuContext {
    /// Acquire a GPU adapter and compile the compute pipelines.
    ///
    /// Returns an error when no compatible adapter exists (headless CI,
    /// missing drivers); callers should fall back to `CpuBackend`.
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| QuantaError::InvalidState("no compatible GPU adapter found".into()))?;

        let adapter_info = adapter.get_info();

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("quantars-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::default(),
            },
            None,
        ))
        .map_err(|e| QuantaError::InvalidState(format!("GPU device request failed: {e}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quantars kernels"),
            source: wgpu::ShaderSource::Wgsl(KERNELS_SHADER.into()),
        });

        let make_pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Ok(GpuContext {
            matmul_pipeline: make_pipeline("matmul"),
            matvec_pipeline: make_pipeline("matvec"),
            batched_pipeline: make_pipeline("matmul_batched"),
            device,
            queue,
            adapter_info,
        })
    }

    /// Human-readable adapter description (name, backend API).
    pub fn adapter_description(&self) -> String {
        format!(
            "{} ({:?})",
            self.adapter_info.name, self.adapter_info.backend
        )
    }

    /// Upload inputs, dispatch one of the kernels, and read back `out_len`
    /// complex values.
    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        dims: Dims,
        a_data: &[[f32; 2]],
        b_data: &[[f32; 2]],
        out_len: usize,
        workgroups: (u32, u32, u32),
    ) -> Result<Vec<C64>> {
        let dims_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dims"),
                contents: bytemuck::bytes_of(&dims),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("a"),
                contents: bytemuck::cast_slice(a_data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let b_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("b"),
                contents: bytemuck::cast_slice(b_data),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let out_size = (out_len * std::mem::size_of::<[f32; 2]>()) as u64;
        let c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kernel bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kernel encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kernel pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }
        encoder.copy_buffer_to_buffer(&c_buf, 0, &staging, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        // Synchronous readback.
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| QuantaError::InvalidState("GPU readback channel closed".into()))?
            .map_err(|e| QuantaError::InvalidState(format!("GPU buffer mapping failed: {e:?}")))?;

        let out = {
            let mapped = slice.get_mapped_range();
            let raw: &[[f32; 2]] = bytemuck::cast_slice(&mapped);
            raw.iter()
                .map(|v| C64::new(v[0] as f64, v[1] as f64))
                .collect()
        };
        staging.unmap();
        Ok(out)
    }

    /// Complex matrix product C = A·B executed on the GPU in f32.
    pub fn matmul(&self, a: &Array2<C64>, b: &Array2<C64>) -> Result<Array2<C64>> {
        let (m, k) = a.dim();
        let (k2, n) = b.dim();
        if k != k2 {
            return Err(QuantaError::DimensionMessage(format!(
                "gpu matmul: inner dimensions differ: {} vs {}",
                k, k2
            )));
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(Array2::zeros((m, n)));
        }

        let flat = self.dispatch(
            &self.matmul_pipeline,
            Dims {
                m: m as u32,
                k: k as u32,
                n: n as u32,
                batch: 1,
            },
            &to_f32_interleaved(a.iter().cloned()),
            &to_f32_interleaved(b.iter().cloned()),
            m * n,
            (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
        )?;
        Ok(Array2::from_shape_vec((m, n), flat).expect("gpu matmul: output shape mismatch"))
    }

    /// Complex matrix-vector product y = A·x executed on the GPU in f32.
    pub fn matvec(&self, a: &Array2<C64>, x: &Array1<C64>) -> Result<Array1<C64>> {
        let (m, k) = a.dim();
        if x.len() != k {
            return Err(QuantaError::DimensionMismatch {
                expected: k,
                got: x.len(),
            });
        }
        if m == 0 || k == 0 {
            return Ok(Array1::zeros(m));
        }

        let flat = self.dispatch(
            &self.matvec_pipeline,
            Dims {
                m: m as u32,
                k: k as u32,
                n: 1,
                batch: 1,
            },
            &to_f32_interleaved(a.iter().cloned()),
            &to_f32_interleaved(x.iter().cloned()),
            m,
            (m.div_ceil(64) as u32, 1, 1),
        )?;
        Ok(Array1::from_vec(flat))
    }

    /// Batched complex matrix product: `out[i] = a[i] · b[i]` for matrices of
    /// identical shapes, in a single dispatch.
    ///
    /// This is the access pattern of blocked tensor contractions in
    /// MPS/MPO algorithms (many small same-shaped multiplies), where
    /// per-product dispatch overhead would dominate.
    pub fn matmul_batched(&self, a: &[Array2<C64>], b: &[Array2<C64>]) -> Result<Vec<Array2<C64>>> {
        if a.len() != b.len() {
            return Err(QuantaError::DimensionMessage(format!(
                "gpu matmul_batched: {} A matrices vs {} B matrices",
                a.len(),
                b.len()
            )));
        }
        if a.is_empty() {
            return Ok(Vec::new());
        }
        let (m, k) = a[0].dim();
        let (k2, n) = b[0].dim();
        if k != k2 {
            return Err(QuantaError::DimensionMessage(format!(
                "gpu matmul_batched: inner dimensions differ: {} vs {}",
                k, k2
            )));
        }
        for (i, (ai, bi)) in a.iter().zip(b.iter()).enumerate() {
            if ai.dim() != (m, k) || bi.dim() != (k, n) {
                return Err(QuantaError::DimensionMessage(format!(
                    "gpu matmul_batched: batch {} has shape {:?}·{:?}, expected ({m},{k})·({k},{n})",
                    i,
                    ai.dim(),
                    bi.dim()
                )));
            }
        }
        let batch = a.len();

        let flat = self.dispatch(
            &self.batched_pipeline,
            Dims {
                m: m as u32,
                k: k as u32,
                n: n as u32,
                batch: batch as u32,
            },
            &to_f32_interleaved(a.iter().flat_map(|mat| mat.iter().cloned())),
            &to_f32_interleaved(b.iter().flat_map(|mat| mat.iter().cloned())),
            batch * m * n,
            (n.div_ceil(16) as u32, m.div_ceil(16) as u32, batch as u32),
        )?;

        Ok(flat
            .chunks_exact(m * n)
            .map(|chunk| {
                Array2::from_shape_vec((m, n), chunk.to_vec())
                    .expect("gpu matmul_batched: output shape mismatch")
            })
            .collect())
    }
}

/// `LinalgBackend` implementation with GPU-accelerated matrix products.
///
/// Decompositions (SVD, eigh) currently delegate to [`CpuBackend`]; the
/// trait-level plumbing means physics code written against `LinalgBackend`
/// picks up GPU acceleration without changes as more kernels land.
pub struct GpuBackend {
    context: GpuContext,
    cpu: CpuBackend,
}

impl GpuBackend {
    /// Create a GPU backend; fails when no adapter is available.
    pub fn new() -> Result<Self> {
        Ok(GpuBackend {
            context: GpuContext::new()?,
            cpu: CpuBackend,
        })
    }

    /// Description of the underlying adapter.
    pub fn adapter_description(&self) -> String {
        self.context.adapter_description()
    }

    /// Access the raw GPU context (matvec, batched products, …).
    pub fn context(&self) -> &GpuContext {
        &self.context
    }
}

impl LinalgBackend for GpuBackend {
    fn svd(&self, a: &Array2<C64>) -> Result<SvdResult> {
        self.cpu.svd(a)
    }

    fn truncated_svd(&self, a: &Array2<C64>, max_singular_values: usize) -> Result<SvdResult> {
        self.cpu.truncated_svd(a, max_singular_values)
    }

    fn eigh(&self, a: &Array2<C64>) -> Result<EighResult> {
        self.cpu.eigh(a)
    }

    fn matmul(&self, a: &Array2<C64>, b: &Array2<C64>) -> Result<Array2<C64>> {
        self.context.matmul(a, b)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_matmul(a: &Array2<C64>, b: &Array2<C64>) -> Array2<C64> {
        CpuBackend.matmul(a, b).unwrap()
    }

    fn pseudo_random_matrix(rows: usize, cols: usize, seed: u64) -> Array2<C64> {
        // Deterministic xorshift fill, values in [−1, 1].
        let mut state = seed | 1;
        let mut next = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i64) as f64 / i64::MAX as f64
        };
        Array2::from_shape_fn((rows, cols), |_| C64::new(next(), next()))
    }

    #[test]
    fn test_gpu_matmul_matches_cpu() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no adapter): {e}");
                return;
            }
        };
        eprintln!("GPU adapter: {}", ctx.adapter_description());

        let a = pseudo_random_matrix(37, 23, 0xabcdef);
        let b = pseudo_random_matrix(23, 41, 0x123456);

        let gpu = ctx.matmul(&a, &b).unwrap();
        let cpu = cpu_matmul(&a, &b);

        let mut max_err = 0.0f64;
        for (g, c) in gpu.iter().zip(cpu.iter()) {
            max_err = max_err.max((g - c).norm());
        }
        // f32 GPU arithmetic vs f64 CPU: allow 1e-4 absolute for k = 23.
        assert!(
            max_err < 1e-4,
            "GPU/CPU matmul mismatch: max abs error = {}",
            max_err
        );
    }

    #[test]
    fn test_gpu_matvec_matches_cpu() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no adapter): {e}");
                return;
            }
        };

        let a = pseudo_random_matrix(53, 29, 0xfeed);
        let x_mat = pseudo_random_matrix(29, 1, 0xbeef);
        let x = Array1::from_iter(x_mat.iter().cloned());

        let gpu = ctx.matvec(&a, &x).unwrap();
        let cpu = cpu_matmul(&a, &x_mat);

        for (r, g) in gpu.iter().enumerate() {
            assert!(
                (g - cpu[(r, 0)]).norm() < 1e-4,
                "matvec row {}: GPU {} vs CPU {}",
                r,
                g,
                cpu[(r, 0)]
            );
        }
    }

    #[test]
    fn test_gpu_batched_matmul_matches_cpu() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("skipping GPU test (no adapter): {e}");
                return;
            }
        };

        // 24 small 12×8 · 8×10 products — the MPS contraction access pattern.
        let batch = 24;
        let a: Vec<Array2<C64>> = (0..batch)
            .map(|i| pseudo_random_matrix(12, 8, 0x1000 + i as u64))
            .collect();
        let b: Vec<Array2<C64>> = (0..batch)
            .map(|i| pseudo_random_matrix(8, 10, 0x2000 + i as u64))
            .collect();

        let gpu = ctx.matmul_batched(&a, &b).unwrap();
        assert_eq!(gpu.len(), batch);

        for ((ga, (ai, bi)), idx) in gpu.iter().zip(a.iter().zip(b.iter())).zip(0..) {
            let cpu = cpu_matmul(ai, bi);
            for (g, c) in ga.iter().zip(cpu.iter()) {
                assert!(
                    (g - c).norm() < 1e-4,
                    "batched matmul batch {} mismatch: GPU {} vs CPU {}",
                    idx,
                    g,
                    c
                );
            }
        }
    }

    #[test]
    fn test_gpu_backend_trait_dispatch() {
        let backend = match GpuBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("skipping GPU test (no adapter): {e}");
                return;
            }
        };

        // matmul through the LinalgBackend trait object.
        let a = pseudo_random_matrix(8, 8, 0x42);
        let b = pseudo_random_matrix(8, 8, 0x77);
        let via_trait: &dyn LinalgBackend = &backend;
        let gpu = via_trait.matmul(&a, &b).unwrap();
        let cpu = cpu_matmul(&a, &b);
        for (g, c) in gpu.iter().zip(cpu.iter()) {
            assert!((g - c).norm() < 1e-4);
        }

        // Decompositions delegate to the CPU and stay f64-exact.
        let h = {
            let m = pseudo_random_matrix(6, 6, 0x99);
            // Hermitize.
            let mut out = Array2::<C64>::zeros((6, 6));
            for r in 0..6 {
                for c in 0..6 {
                    out[(r, c)] = (m[(r, c)] + m[(c, r)].conj()) * 0.5;
                }
            }
            out
        };
        let eig = via_trait.eigh(&h).unwrap();
        assert_eq!(eig.eigenvalues.len(), 6);
    }
}
