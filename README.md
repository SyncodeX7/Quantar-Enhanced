# Quantar Enhanced

Quantar Enhanced is a quantum computing and physics toolkit built around the
**Quantar** programming language. It ships as a compiled package: the
quantum simulator, gate kernels, OpenQASM 3 export, IBM Quantum hardware
client, **and the language itself** are implemented in Rust, with a Python
fallback layer for compatibility.

* Language name: **Quantar** — source files end in `.qtr`
* Package name: **`quantar-enhanced`**
* CLI: **`qtr`**

## What is new in Quantar Enhanced 2.0

* **Compiled Quantar.** `qtr build prog.qtr -o prog.qtb` compiles your program
  to native bytecode; `qtr run --native prog.qtr` compiles and executes on a
  Rust stack VM (register-allocated expressions, peephole superinstructions,
  native hot-loop specialization); `qtr run prog.qtb` runs prebuilt bytecode.
* **Much faster.** Compiled bytecode runs ~3-4x faster than CPython for
  arithmetic loops; the Rust state-vector simulator is up to ~26x faster than
  the pure-Python simulator on circuit workloads (see [Performance](#performance)).
* **Rust rewrite.** Quantum kernels, gate batching/fusion, OpenQASM 3 export,
  the bytecode compiler/VM, and the IBM Quantum REST client are Rust.
* **Real IBM Quantum hardware.** `quantum.IBMBackend` submits OpenQASM 3 to
  IBM Quantum through the sampler runtime API (see [IBM Quantum hardware](#ibm-quantum-hardware)).
* **Rust-accelerated OpenQASM 3** export for recorded circuits with a Python fallback.

## Requirements

* Python 3.12+
* Rust toolchain for building from source; the published wheel bundles the
  compiled `quantar_kernels` extension.
* NumPy (installed automatically); `openqasm3[parser]` for QASM parsing.

## Installation

```bash
pip install quantar-enhanced
```

```bash
uv pip install quantar-enhanced
```

Optional extras:

```bash
pip install quantar-enhanced[backends]     # pennylane, qiskit, qbraid, qiskit-aer
pip install quantar-enhanced[optimization] # scipy
pip install quantar-enhanced[lsp]          # language server
```

## Starting a project

```bash
qtr new my-project
cd my-project
qtr run
qtr check
qtr compile
```

`qtr new` scaffolds `pyproject.toml`, `src/main.qtr`, and `README.md`.
The `[tool.quantar]` table configures `entry`, `output`, `compile-to`, `mode`,
`rust`, `jobs`, and `native`; command-line flags override it.

## The language

A `.qtr` file is Python plus Quantar's built-in gate operators and quantum
syntax. Everything Python supports works; Quantar adds gate operators and
quantum helpers.

```python
import quantum
from quantum import QuantumComputer

q = QuantumComputer(3)

# gate operators
q[0] <-> q[1]      # swap
q[1] <-s-> q[2]    # sqrt-swap
q[2] <-i-> q[0]    # i-swap
q[0] <-> q[1]      # swap back

q.apply_gate(quantum.h_MAT(), [0])
q.qft(list(q))

print(q.state_vector)
print(quantum.to_openqasm3(3, "demo", q.op_hist))
```

```bash
qtr run program.qtr
qtr run --rust program.qtr          # Rust state-vector backend
qtr run --native program.qtr        # compile to bytecode, execute on the Rust VM
qtr build program.qtr -o program.qtb
qtr run program.qtb
qtr check program.qtr
qtr lower program.qtr -o lowered.py
qtr compile program.qtr             # build a standalone binary
```

### Compiled bytecode

`qtr build` emits `.qtb`, a versioned bytecode container (`QUANTAR\0BYTECODE`
magic + length + JSON payload) loaded by the Rust `quantar_kernels` extension.
The Rust VM supports:

* full expression/statement compilation, locals, globals, closures, keyword
  and varargs calls, comprehensions, slices, f-strings, imports, `with`;
* register-assigned expressions (`REG_*` ops) emitted by the compiler;
* peephole superinstructions fused at load time (`FAST_BIN_LOCAL*`);
* a native specialized loop for integer `for i in range(...)` bodies
  (i128 accumulation with safe fallback to the general interpreter);
* transparent Python interop (`LOAD_NAME` falls back to imported Python
  objects; unknown callables are dispatched to Python).

## Quantum computing

```python
import quantum

qc = quantum.QuantumComputer(4)
h = quantum.h_MAT()
for qubit in qc.qubits:
    qubit.apply_gate(h)

qc.qft(list(qc))
print(qc.state_vector)
print(qc.sample_counts(shots=1024))
```

### Backends

* **Python** simulator (default fallback).
* **Rust** state-vector backend: `quantum.use_backend("rust")` or
  `QUANTAR_BACKEND=rust`. Built automatically with `cargo` when available.

```python
import quantum
quantum.use_backend("rust")
qc = quantum.QuantumComputer(10)
```

### Rust gate batching and fusion

When a program is applied via `apply([...])`, the Rust backend validates the
whole program first, then fuses consecutive **diagonal** gates into one pass
and disjoint **SWAP** runs into one permutation pass (`exec_diagonal_run`,
`exec_swap_run`). Individual gates are still recorded in `op_hist` so
`uncompute` and QASM export see every gate. Rayon parallelizes large states.

### OpenQASM 3

```python
qasm = quantum.to_openqasm3(num_qubits, "circuit_name", qc.op_hist)
```

Export is rendered in Rust (`qasm_export`) when the extension is loaded, with
a pure-Python fallback. Gate names, `ctrl(@)`/`inv @` modifiers, `cp`, `ccx`,
`cswap`, and `U(theta, phi, lambda)` synthesis from unitaries are supported.
OpenQASM 3 programs can be parsed back with `quantum.parse_qasm`.

## IBM Quantum hardware

`quantum.IBMBackend` (implemented on top of a Rust HTTP/JSON client with a
pure-Python `urllib` fallback) submits an OpenQASM 3 program to **IBM Quantum**
using the sampler runtime API, polls the job, and returns measurement counts.

```python
import os
from quantum import QuantumComputer, IBMBackend

os.environ["IBM_QUANTUM_API_KEY"] = "..."          # IBM Cloud IAM API key
os.environ["IBM_QUANTUM_SERVICE_CRN"] = "crn:v1:..."  # instance CRN
# os.environ["IBM_QUANTUM_BASE_URL"] = "https://quantum.cloud.ibm.com/api/v1"
# EU: https://eu-de.quantum.cloud.ibm.com/api/v1

import quantum

qc = quantum.QuantumComputer(2)
qc.apply_gate(quantum.h_MAT(), [0])                # build your circuit
qasm = quantum.to_openqasm3(qc.num_qubits, "demo", qc.op_hist)

ibm = IBMBackend(backend="ibm_brisbane", shots=1024)
counts = ibm.run(qasm)                             # {'00': ..., '11': ..., ...}
print(counts)
```

The OpenQASM string can be produced from a recorded circuit:

```python
import quantum
qasm = quantum.to_openqasm3(qc.num_qubits, "demo", qc.op_hist)
counts = ibm.run(qasm)
```

Environment variables:

| Variable | Purpose |
|---|---|
| `IBM_QUANTUM_API_KEY` (aliases `IBMQ_API_TOKEN`, `QISKIT_IBM_TOKEN`, `IBM_CLOUD_API_KEY`) | IBM Cloud IAM API key |
| `IBM_QUANTUM_SERVICE_CRN` | instance CRN (`Service-CRN` header) |
| `IBM_QUANTUM_BASE_URL` | API base (`https://quantum.cloud.ibm.com/api/v1`; EU `https://eu-de.quantum.cloud.ibm.com/api/v1`) |
| `IBM_QUANTUM_TOKEN_URL` | IAM token endpoint (`https://iam.cloud.ibm.com/identity/token`) |
| `IBM_QUANTUM_BACKEND` | default backend name |

Under the hood the Rust client performs `POST {token_url}` with
`grant_type=urn:ibm:params:oauth:grant-type:apikey`, sends
`Authorization: Bearer`, `Service-CRN`, `IBM-API-Version`, `Content-Type`,
submits `{program_id:"sampler", backend, params:{pubs:[[qasm, null, shots]], version:2}}`
to `POST /api/v1/jobs`, polls `GET /api/v1/jobs/{id}`, reads
`GET /api/v1/jobs/{id}/results`, and extracts measurement samples from
`results[0].data.c.samples` (hex strings such as `0x3`). Counts are keyed by
bitstring. Real hardware calls require a valid IBM Quantum API key; without
one the local simulator remains available.

## Performance

On this machine (`python test/pytests/bench_backend.py`, median of repeated runs):

**Compiled bytecode vs CPython 3.14** (`bench/speedup.py`):

| n | CPython | Quantar native | speedup |
|---|---|---|---|
| 200,000 | ~17 ms | ~3.6 ms | ~4.7x |
| 1,000,000 | ~56 ms | ~18 ms | ~3.1x |
| 5,000,000 | ~280 ms | ~90 ms | ~3.1x |

**Rust simulator vs Python simulator:**

| workload | python | rust | speedup |
|---|---|---|---|
| 10q: 100 H gates | 6.97 ms | 0.26 ms | 26.5x |
| 16q: 100 H gates | 102.0 ms | 5.2 ms | 19.6x |
| 16q: 100 H via apply() | 94.4 ms | 4.9 ms | 19.4x |
| 16q: 8 fused SWAP | 1.3 ms | 0.12 ms | 10.6x |
| 12q: QFT | 5.2 ms | 0.71 ms | 7.4x |
| 16q: 64 fused CP | 36.0 ms | 7.2 ms | 5.0x |

Run `python bench/speedup.py` and `python test/pytests/bench_backend.py` to reproduce.

## Compatibility

* Python execution (`qtr run`, no `--native`) remains available.
* `qtr lower` emits Python from Quantar.
* `qtr compile` builds a standalone binary with PyInstaller.
* `--rust` selects the Rust state-vector backend; `--native` selects the Rust VM.

## Packaging and publishing

```bash
python -m build            # sdist + wheel; maturin builds the Rust extension
pip install quantar-enhanced
```

The Rust crate `quantar-kernels` exposes `quantum.quantar_kernels` (PyO3)
with `run_bytecode`, `validate_bytecode`, `qasm_export`, `ibm_*`, quantum
kernels, seeding, and physics functions; a pure-Python fallback ships as well.

## Development

```bash
cd rust && cargo build --release && cargo test
python -m pytest test
```

No comments are used in generated code; sources are kept clean.

## License

See [LICENSE](LICENSE).
