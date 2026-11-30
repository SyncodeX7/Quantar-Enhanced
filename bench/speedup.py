from __future__ import annotations

import json
import statistics
import time

from lang_systems import bytecode
from quantum import backend


COMPUTE_SRC = """
def spin(n):
    total = 0
    for i in range(n):
        total = (total + i * 3) % 1000000007
    return total

print(spin(N))
"""


def _python_compute(n: int) -> float:
    start = time.perf_counter()
    g: dict = {}
    exec(compile(COMPUTE_SRC.replace("N", str(n)), "x", "exec"), g)
    return time.perf_counter() - start


def _native_compute(n: int) -> float:
    payload = bytecode.compile_source(COMPUTE_SRC.replace("N", str(n)))
    text = json.dumps(payload)
    kernels = backend.get_backend_module()
    kernels.run_bytecode(text)
    start = time.perf_counter()
    kernels.run_bytecode(text)
    return time.perf_counter() - start


def _bench(fn, repeats: int = 3, *args) -> float:
    samples = [fn(*args) for _ in range(repeats)]
    return statistics.median(samples)


def main() -> None:
    print("== Compiled bytecode (native Rust VM) vs CPython ==")
    print(f"{'n':>10} {'python':>12} {'quantar-native':>16} {'speedup':>10}")
    for n in (200_000, 1_000_000, 5_000_000):
        py = _bench(_python_compute, 3, n)
        native = _bench(_native_compute, 3, n)
        print(f"{n:>10} {py * 1e3:>10.3f}ms {native * 1e3:>14.3f}ms {py / native:>9.2f}x")

    print()
    print("== Rust state-vector simulator vs Python simulator ==")
    print("see: python test/pytests/bench_backend.py  (uses the installed Rust backend)")


if __name__ == "__main__":
    main()
