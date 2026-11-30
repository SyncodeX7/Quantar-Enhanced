from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "https://quantum.cloud.ibm.com/api/v1"
IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"
API_VERSION = "2026-04-15"

_API_KEY_ENVS = (
    "IBM_QUANTUM_API_KEY",
    "IBMQ_API_TOKEN",
    "QISKIT_IBM_TOKEN",
    "IBM_CLOUD_API_KEY",
)

_DONE_STATUSES = {"Completed", "DONE", "Finished", "COMPLETED", "completed"}
_FAILED_STATUSES = {"Failed", "ERROR", "Error", "Cancelled", "Canceled", "FAILED", "CANCELLED"}


def _kernels():
    try:
        from quantum import backend as quantum_backend

        return quantum_backend.get_backend_module()
    except Exception:
        return None


def api_key_from_env() -> str | None:
    for name in _API_KEY_ENVS:
        value = os.environ.get(name)
        if value:
            return value
    return None


class IBMBackend:
    def __init__(
        self,
        api_key: str | None = None,
        backend: str | None = None,
        service_crn: str | None = None,
        base_url: str | None = None,
        token_url: str | None = None,
        shots: int = 1024,
    ) -> None:
        self.api_key = api_key or api_key_from_env()
        self.backend = backend or os.environ.get("IBM_QUANTUM_BACKEND", "ibm_brisbane")
        self.service_crn = service_crn or os.environ.get("IBM_QUANTUM_SERVICE_CRN")
        self.base_url = (base_url or os.environ.get("IBM_QUANTUM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.token_url = token_url or os.environ.get("IBM_QUANTUM_TOKEN_URL") or IAM_TOKEN_URL
        self.shots = shots
        self._token: str | None = None

    @property
    def native(self) -> bool:
        kernels = _kernels()
        return kernels is not None and hasattr(kernels, "ibm_submit_sampler")

    def require_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError(
                "IBM Quantum API key required; pass api_key= or set IBM_QUANTUM_API_KEY"
            )
        return self.api_key

    def token(self) -> str:
        if self._token is not None:
            return self._token
        key = self.require_api_key()
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "ibm_token"):
            self._token = kernels.ibm_token(key, self.token_url)
        else:
            self._token = self._python_token(key)
        return self._token

    def _python_token(self, api_key: str) -> str:
        data = urllib.parse.urlencode(
            {"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": api_key}
        ).encode()
        request = urllib.request.Request(
            self.token_url,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))
        token = payload.get("access_token")
        if not token:
            raise RuntimeError(f"no access_token in token response: {payload}")
        return token

    def _python_request(self, method: str, url: str, payload: Any = None) -> Any:
        headers = {
            "Authorization": f"Bearer {self.token()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "IBM-API-Version": API_VERSION,
        }
        if self.service_crn:
            headers["Service-CRN"] = self.service_crn
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')}") from error
        return json.loads(text) if text else None

    def list_backends(self) -> Any:
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "ibm_list_backends"):
            return json.loads(
                kernels.ibm_list_backends(self.require_api_key(), self.base_url, self.service_crn)
            )
        return self._python_request("GET", f"{self.base_url}/backends")

    def submit(self, qasm: str, backend: str | None = None, shots: int | None = None) -> str:
        backend_name = backend or self.backend
        shot_count = shots or self.shots
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "ibm_submit_sampler"):
            return kernels.ibm_submit_sampler(
                self.require_api_key(),
                self.base_url,
                self.service_crn,
                backend_name,
                qasm,
                shot_count,
            )
        payload = {
            "program_id": "sampler",
            "backend": backend_name,
            "params": {"pubs": [[qasm, None, shot_count]], "version": 2},
        }
        response = self._python_request("POST", f"{self.base_url}/jobs", payload)
        job_id = response.get("id") or response.get("job_id")
        if not job_id:
            raise RuntimeError(f"no job id in submit response: {response}")
        return job_id

    def job_status(self, job_id: str) -> Any:
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "ibm_job_status"):
            return json.loads(
                kernels.ibm_job_status(
                    self.require_api_key(), self.base_url, self.service_crn, job_id
                )
            )
        return self._python_request("GET", f"{self.base_url}/jobs/{urllib.parse.quote(job_id)}")

    def job_results(self, job_id: str) -> Any:
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "ibm_job_results"):
            return json.loads(
                kernels.ibm_job_results(
                    self.require_api_key(), self.base_url, self.service_crn, job_id
                )
            )
        return self._python_request(
            "GET", f"{self.base_url}/jobs/{urllib.parse.quote(job_id)}/results"
        )

    def wait(self, job_id: str, poll_seconds: float = 5.0, timeout: float = 1800.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self.job_status(job_id)
            state = _job_state(status)
            if state in _DONE_STATUSES:
                return status
            if state in _FAILED_STATUSES:
                raise RuntimeError(f"IBM job {job_id} failed: {status}")
            time.sleep(poll_seconds)
        raise TimeoutError(f"IBM job {job_id} did not finish within {timeout}s")

    def counts(self, results: Any, shots: int | None = None) -> dict[str, int]:
        shot_count = shots or self.shots
        kernels = _kernels()
        if kernels is not None and hasattr(kernels, "ibm_parse_counts"):
            raw = json.dumps(results)
            pairs = kernels.ibm_parse_counts(raw, shot_count)
            return {key: count for key, count in pairs}
        return _python_counts(results)

    def run(
        self,
        qasm_or_gates: Any,
        backend: str | None = None,
        shots: int | None = None,
        num_qubits: int | None = None,
        circuit_name: str = "quantar",
        poll_seconds: float = 5.0,
        timeout: float = 1800.0,
    ) -> dict[str, int]:
        qasm = to_qasm(qasm_or_gates, num_qubits=num_qubits, circuit_name=circuit_name)
        shot_count = shots or self.shots
        job_id = self.submit(qasm, backend=backend, shots=shot_count)
        self.wait(job_id, poll_seconds=poll_seconds, timeout=timeout)
        results = self.job_results(job_id)
        return self.counts(results, shots=shot_count)

    def run_qasm(self, qasm: str, backend: str | None = None, shots: int | None = None, **kwargs: Any) -> dict[str, int]:
        return self.run(qasm, backend=backend, shots=shots, **kwargs)


def _job_state(status: Any) -> str:
    if isinstance(status, dict):
        for key in ("status", "state", "job_status"):
            value = status.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                inner = value.get("status") or value.get("state")
                if isinstance(inner, str):
                    return inner
        return ""
    return str(status)


def _python_counts(results: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    pubs = results.get("results") if isinstance(results, dict) else results
    if isinstance(results, dict) and pubs is None:
        pubs = [results]
    if not isinstance(pubs, list):
        return counts
    for entry in pubs:
        samples = None
        try:
            samples = entry["data"]["c"]["samples"]
        except (KeyError, TypeError):
            continue
        for sample in samples or []:
            key = _sample_key(sample)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _sample_key(sample: Any) -> str:
    if isinstance(sample, int):
        return format(sample, "b")
    text = str(sample).strip()
    if text.lower().startswith("0x"):
        try:
            return format(int(text, 16), "b")
        except ValueError:
            return text
    if text and set(text) <= {"0", "1"}:
        return text
    return text


def to_qasm(qasm_or_gates: Any, num_qubits: int | None = None, circuit_name: str = "quantar") -> str:
    if isinstance(qasm_or_gates, str):
        return qasm_or_gates
    from quantum.qasm import to_openqasm3

    if num_qubits is None:
        num_qubits = _infer_qubits(qasm_or_gates)
    return to_openqasm3(num_qubits, circuit_name, qasm_or_gates)


def _infer_qubits(gates: Any) -> int:
    highest = 0
    for gate in gates:
        for index in list(getattr(gate, "controls", [])) + list(getattr(gate, "targets", [])):
            highest = max(highest, int(index) + 1)
    return max(highest, 1)
