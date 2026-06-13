//! TCP transport for multi-node execution (prototype).
//!
//! A minimal coordinator/worker model over plain `TcpStream`s:
//!
//! - A [`WorkerServer`] registers named task handlers
//!   (`Value → Value` over JSON) and serves them on a socket; run one per
//!   node/process.
//! - A [`RemoteCluster`] connects to a set of workers and scatters task
//!   parameter lists across them round-robin, gathering results in task
//!   order — the same collective shape as [`crate::LocalCluster`].
//!
//! ## Wire protocol
//!
//! Length-prefixed JSON: each message is a 4-byte big-endian byte count
//! followed by a JSON document.
//!
//! Request:  `{"task": "<name>", "params": <value>}`
//! Response: `{"ok": true, "result": <value>}` or
//!           `{"ok": false, "error": "<message>"}`
//!
//! The built-in task `__ping` answers `"pong"` and is used by
//! [`RemoteCluster::connect`] as a health check.
//!
//! ## Scope
//!
//! This is the v1.0 transport prototype: real sockets and multiple OS
//! processes work today (workers are just binaries calling
//! [`WorkerServer::serve`]). MPI and gRPC transports can replace this module
//! behind the same collective API later.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Arc;

use serde_json::{Value, json};

use crate::{QuantaError, Result};

type Handler = Box<dyn Fn(Value) -> std::result::Result<Value, String> + Send + Sync>;

// ---------------------------------------------------------------------------
// Framing
// ---------------------------------------------------------------------------

fn write_message(stream: &mut TcpStream, value: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| QuantaError::InvalidState(format!("serialize: {e}")))?;
    let len = (bytes.len() as u32).to_be_bytes();
    stream
        .write_all(&len)
        .and_then(|_| stream.write_all(&bytes))
        .map_err(|e| QuantaError::InvalidState(format!("tcp write: {e}")))
}

fn read_message(stream: &mut TcpStream) -> Result<Option<Value>> {
    let mut len_buf = [0u8; 4];
    match stream.read_exact(&mut len_buf) {
        Ok(()) => {}
        // Clean EOF between messages = peer closed the session.
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(QuantaError::InvalidState(format!("tcp read: {e}"))),
    }
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > 256 * 1024 * 1024 {
        return Err(QuantaError::InvalidState(format!(
            "tcp message too large: {len} bytes"
        )));
    }
    let mut buf = vec![0u8; len];
    stream
        .read_exact(&mut buf)
        .map_err(|e| QuantaError::InvalidState(format!("tcp read body: {e}")))?;
    let value = serde_json::from_slice(&buf)
        .map_err(|e| QuantaError::InvalidState(format!("deserialize: {e}")))?;
    Ok(Some(value))
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

/// A worker node: a registry of named task handlers served over TCP.
#[derive(Default)]
pub struct WorkerServer {
    handlers: HashMap<String, Handler>,
}

impl WorkerServer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a handler for `name`. The handler receives the task
    /// parameters as JSON and returns either a JSON result or an error
    /// string (forwarded verbatim to the coordinator).
    pub fn register<F>(&mut self, name: &str, handler: F) -> &mut Self
    where
        F: Fn(Value) -> std::result::Result<Value, String> + Send + Sync + 'static,
    {
        self.handlers.insert(name.to_string(), Box::new(handler));
        self
    }

    /// Bind to `addr` (use port 0 for an ephemeral port) and serve forever on
    /// a background thread. Returns the actual bound address.
    ///
    /// The prototype offers no graceful shutdown: the thread runs until the
    /// process exits, which matches the one-worker-per-process deployment.
    pub fn spawn<A: ToSocketAddrs>(self, addr: A) -> Result<SocketAddr> {
        let listener = TcpListener::bind(addr)
            .map_err(|e| QuantaError::InvalidState(format!("tcp bind: {e}")))?;
        let local = listener
            .local_addr()
            .map_err(|e| QuantaError::InvalidState(format!("tcp local_addr: {e}")))?;

        let handlers = Arc::new(self.handlers);
        std::thread::spawn(move || {
            for conn in listener.incoming().flatten() {
                let handlers = Arc::clone(&handlers);
                std::thread::spawn(move || {
                    let _ = serve_connection(conn, &handlers);
                });
            }
        });
        Ok(local)
    }
}

fn serve_connection(mut stream: TcpStream, handlers: &HashMap<String, Handler>) -> Result<()> {
    while let Some(request) = read_message(&mut stream)? {
        let task = request
            .get("task")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let params = request.get("params").cloned().unwrap_or(Value::Null);

        let response = if task == "__ping" {
            json!({"ok": true, "result": "pong"})
        } else {
            match handlers.get(&task) {
                Some(handler) => match handler(params) {
                    Ok(result) => json!({"ok": true, "result": result}),
                    Err(msg) => json!({"ok": false, "error": msg}),
                },
                None => json!({"ok": false, "error": format!("unknown task: {task}")}),
            }
        };
        write_message(&mut stream, &response)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Coordinator
// ---------------------------------------------------------------------------

/// Coordinator side: a set of connected workers with scatter/gather
/// collectives mirroring [`crate::LocalCluster`].
pub struct RemoteCluster {
    workers: Vec<SocketAddr>,
}

impl RemoteCluster {
    /// Connect to the given workers, health-checking each with `__ping`.
    pub fn connect(addrs: &[SocketAddr]) -> Result<Self> {
        if addrs.is_empty() {
            return Err(QuantaError::InvalidState(
                "RemoteCluster: need at least one worker".into(),
            ));
        }
        for &addr in addrs {
            let mut stream = TcpStream::connect(addr)
                .map_err(|e| QuantaError::InvalidState(format!("connect {addr}: {e}")))?;
            write_message(&mut stream, &json!({"task": "__ping"}))?;
            let reply = read_message(&mut stream)?
                .ok_or_else(|| QuantaError::InvalidState(format!("{addr}: closed on ping")))?;
            if reply.get("result").and_then(Value::as_str) != Some("pong") {
                return Err(QuantaError::InvalidState(format!(
                    "{addr}: bad ping reply: {reply}"
                )));
            }
        }
        Ok(RemoteCluster {
            workers: addrs.to_vec(),
        })
    }

    /// Number of connected workers.
    pub fn n_workers(&self) -> usize {
        self.workers.len()
    }

    /// Scatter `params` (one entry per task) over the workers round-robin and
    /// gather the results in task order.
    ///
    /// Each worker runs its share of tasks sequentially over one connection;
    /// the per-worker streams run concurrently. The first task error aborts
    /// the collective.
    pub fn scatter_map(&self, task: &str, params: Vec<Value>) -> Result<Vec<Value>> {
        let n_tasks = params.len();
        let mut results: Vec<Option<Value>> = (0..n_tasks).map(|_| None).collect();

        // Round-robin partition: worker w takes tasks w, w + W, w + 2W, …
        let assignments: Vec<Vec<(usize, &Value)>> = (0..self.workers.len())
            .map(|w| {
                params
                    .iter()
                    .enumerate()
                    .skip(w)
                    .step_by(self.workers.len())
                    .collect()
            })
            .collect();

        let outcomes: Vec<Result<Vec<(usize, Value)>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .workers
                .iter()
                .zip(assignments.iter())
                .map(|(&addr, tasks)| {
                    scope.spawn(move || -> Result<Vec<(usize, Value)>> {
                        if tasks.is_empty() {
                            return Ok(Vec::new());
                        }
                        let mut stream = TcpStream::connect(addr).map_err(|e| {
                            QuantaError::InvalidState(format!("connect {addr}: {e}"))
                        })?;
                        let mut out = Vec::with_capacity(tasks.len());
                        for &(idx, p) in tasks {
                            write_message(&mut stream, &json!({"task": task, "params": p}))?;
                            let reply = read_message(&mut stream)?.ok_or_else(|| {
                                QuantaError::InvalidState(format!(
                                    "{addr}: connection closed mid-task"
                                ))
                            })?;
                            if reply.get("ok").and_then(Value::as_bool) != Some(true) {
                                let msg = reply
                                    .get("error")
                                    .and_then(Value::as_str)
                                    .unwrap_or("unknown error");
                                return Err(QuantaError::InvalidState(format!(
                                    "task {idx} on {addr}: {msg}"
                                )));
                            }
                            out.push((idx, reply.get("result").cloned().unwrap_or(Value::Null)));
                        }
                        Ok(out)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(QuantaError::InvalidState("worker thread panicked".into()))
                    })
                })
                .collect()
        });

        for outcome in outcomes {
            for (idx, value) in outcome? {
                results[idx] = Some(value);
            }
        }
        results
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                r.ok_or_else(|| QuantaError::InvalidState(format!("task {i} produced no result")))
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn_square_worker() -> SocketAddr {
        let mut server = WorkerServer::new();
        server.register("square", |params: Value| {
            let x = params
                .as_f64()
                .ok_or_else(|| "params must be a number".to_string())?;
            Ok(json!(x * x))
        });
        server.spawn("127.0.0.1:0").unwrap()
    }

    #[test]
    fn test_scatter_map_two_workers_ordered() {
        let addrs = [spawn_square_worker(), spawn_square_worker()];
        let cluster = RemoteCluster::connect(&addrs).unwrap();
        assert_eq!(cluster.n_workers(), 2);

        let params: Vec<Value> = (0..10).map(|i| json!(i as f64)).collect();
        let results = cluster.scatter_map("square", params).unwrap();

        let values: Vec<f64> = results.iter().map(|v| v.as_f64().unwrap()).collect();
        let expected: Vec<f64> = (0..10).map(|i| (i as f64) * (i as f64)).collect();
        assert_eq!(values, expected);
    }

    #[test]
    fn test_unknown_task_and_handler_errors_propagate() {
        let addr = spawn_square_worker();
        let cluster = RemoteCluster::connect(&[addr]).unwrap();

        let err = cluster
            .scatter_map("no_such_task", vec![json!(1.0)])
            .unwrap_err();
        assert!(err.to_string().contains("unknown task"));

        let err = cluster
            .scatter_map("square", vec![json!("not a number")])
            .unwrap_err();
        assert!(err.to_string().contains("must be a number"));
    }

    /// Distribute real physics: one DMRG ground-state computation per
    /// transverse-field value, scattered over two workers.
    #[test]
    fn test_distributed_dmrg_field_sweep() {
        use quantars_manybody::{DmrgConfig, Ising1D, dmrg};

        let make_worker = || {
            let mut server = WorkerServer::new();
            server.register("ising_gs", |params: Value| {
                let h = params
                    .get("h")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| "missing field h".to_string())?;
                let model = Ising1D::new(6, 1.0, h);
                let config = DmrgConfig {
                    chi_max: 8,
                    n_sweeps: 6,
                    ..Default::default()
                };
                let result = dmrg(&model.to_mpo(), &config).map_err(|e| e.to_string())?;
                Ok(json!({"h": h, "energy": result.energy}))
            });
            server.spawn("127.0.0.1:0").unwrap()
        };

        let addrs = [make_worker(), make_worker()];
        let cluster = RemoteCluster::connect(&addrs).unwrap();

        let hs = [0.2, 0.6, 1.0, 1.4];
        let params: Vec<Value> = hs.iter().map(|&h| json!({"h": h})).collect();
        let results = cluster.scatter_map("ising_gs", params).unwrap();

        let energies: Vec<f64> = results
            .iter()
            .map(|v| v.get("energy").unwrap().as_f64().unwrap())
            .collect();

        // Ground-state energy decreases monotonically with the field
        // strength (stronger field → lower energy).
        for w in energies.windows(2) {
            assert!(
                w[1] < w[0],
                "E(h) must decrease with h: {:?} for h = {:?}",
                energies,
                hs
            );
        }
        for e in &energies {
            assert!(e.is_finite() && *e < 0.0);
        }
    }
}
