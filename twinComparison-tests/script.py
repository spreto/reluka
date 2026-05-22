##!/bin/python3
"""
Script for running neural-network representation experiments.

What this script does:
    - iterates over experiment configurations
    - selects a subset of methods to run
    - runs an external command
    - measures wall time + user/system CPU time
    - captures stdout/stderr
    - appends results to a CSV file

Notes:
    - user/system CPU time is measured via resource.RUSAGE_CHILDREN,
      which is suitable on Unix-like systems.
    - results are stored row-by-row in a CSV file.
"""

from __future__ import annotations

import csv
import os
import random
import resource
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional
import re
import torch
from torch import nn
from collections import defaultdict


# ============================================================================
# Configuration
# ============================================================================

# Choose which methods to run in this batch.
# Allowed names below must match the keys in METHOD_CONFIGS.
ENABLED_METHODS = [
    "regional-lattice",
    "compositional",
    "polytwin"
]

# Main output directory.
BASE_OUTPUT_DIR = Path("all_3_methods")

# CSV files where runs info will be appended.
RESULTS_CSV = BASE_OUTPUT_DIR / "results.csv"

# Where generated networks will be stored.
NETWORKS_DIR = BASE_OUTPUT_DIR / "networks"

# Optional directory to save raw stdout/stderr for inspection.
LOGS_DIR = BASE_OUTPUT_DIR / "logs"
SAVE_RAW_LOGS = False

# Path to reluka program.
#RELUKA_PATH = Path("~/Documentos/Academia/Code/reluka/bin/Release/reluka").expanduser()
RELUKA_PATH = Path("/var/tmp/spreto/reluka-brucutu/bin/Release/reluka")

# Timeout per external run, in seconds. Set to None to disable timeout.
TIMEOUT_SECONDS: Optional[float] = None

# Whether to stop the whole batch on the first failed run.
STOP_ON_ERROR = False

# Global random seed for reproducibility of experiment scheduling.
#GLOBAL_RANDOM_SEED = 12345 # used for all_3
#GLOBAL_RANDOM_SEED = 51 # used for compositional_polytwin
#GLOBAL_RANDOM_SEED = 18 # used for polytwin_1
#GLOBAL_RANDOM_SEED = 27 # used for polytwin_2

# Neural network experiment grid.
# Example: 5 hidden layers, output layer with 1 neuron,
# and input/hidden width varying from 1 to 7.
HIDDEN_LAYER_COUNTS = [5]
HIDDEN_LAYER_WIDTHS = list(range(1, 7+1))
OUTPUT_LAYER_WIDTHS = [1]

# Number of random networks per configuration.
REPETITIONS_PER_CONFIGURATION = 50

# Integer part of weights and biases in random ReLU--TId neural network.
# Randomly choosen from {-INT_LIMIT, ..., 0, ..., INT_LIMIT}
INT_LIMIT = 1


# ============================================================================
# Data structures
# ============================================================================

@dataclass(frozen=True)
class NetworkSpec:
    hidden_layers: int
    hidden_width: int
    output_width: int


@dataclass(frozen=True)
class MethodConfig:
    name: str
    display_name: str


@dataclass
class ExecutionMetrics:
    wall_time_sec: float
    user_cpu_sec: float
    system_cpu_sec: float
    returncode: int
    timed_out: bool
    stdout: str
    stderr: str


@dataclass
class ResultRow:
    timestamp_utc: str
    run_index: int
    seed: int

    hidden_layers: int
    hidden_width: int
    output_width: int

    network_path: str

    # regional-lattice
    regional_lattice_command: Optional[str] = None
    regional_lattice_returncode: Optional[int] = None
    regional_lattice_timed_out: Optional[bool] = None
    regional_lattice_status: Optional[str] = None
    regional_lattice_error_message: Optional[str] = None
    regional_lattice_wall_time_sec: Optional[float] = None
    regional_lattice_user_cpu_sec: Optional[float] = None
    regional_lattice_system_cpu_sec: Optional[float] = None
    regional_lattice_failures: Optional[int] = None
    regional_lattice_num_regions: Optional[int] = None
    regional_lattice_limodsat_total_complexity: Optional[int] = None

    # compositional
    compositional_command: Optional[str] = None
    compositional_returncode: Optional[int] = None
    compositional_timed_out: Optional[bool] = None
    compositional_status: Optional[str] = None
    compositional_error_message: Optional[str] = None
    compositional_wall_time_sec: Optional[float] = None
    compositional_user_cpu_sec: Optional[float] = None
    compositional_system_cpu_sec: Optional[float] = None
    compositional_equivalent_network_num_neurons: Optional[int] = None
    compositional_limodsat_total_complexity: Optional[int] = None

    # polytwin
    polytwin_command: Optional[str] = None
    polytwin_returncode: Optional[int] = None
    polytwin_timed_out: Optional[bool] = None
    polytwin_status: Optional[str] = None
    polytwin_error_message: Optional[str] = None
    polytwin_wall_time_sec: Optional[float] = None
    polytwin_user_cpu_sec: Optional[float] = None
    polytwin_system_cpu_sec: Optional[float] = None
    polytwin_limodsat_total_complexity: Optional[int] = None


    # ------------------------------------------------------------------
    # Method-specific metrics as explicit CSV columns
    # ------------------------------------------------------------------

    # regional-lattice
    regional_lattice_failures: Optional[int] = None
    regional_lattice_num_regions: Optional[int] = None
    regional_lattice_limodsat_total_complexity: Optional[int] = None

    # compositional
    compositional_equivalent_network_num_neurons: Optional[int] = None
    compositional_limodsat_total_complexity: Optional[int] = None

    # polytwin
    polytwin_limodsat_total_complexity: Optional[int] = None


METHOD_CONFIGS: dict[str, MethodConfig] = {
    "regional-lattice": MethodConfig(name="regional-lattice", display_name="Regional-Lattice"),
    "regional-lattice-lpcount": MethodConfig(name="regional-lattice-lpcount", display_name="Regional-Lattice-LP-count"),
    "compositional": MethodConfig(name="compositional", display_name="Compositional"),
    "polytwin": MethodConfig(name="polytwin", display_name="polytwin")
}


class RandomReLUTIdNetwork(nn.Module):
    """
    Random feedforward neural network with:
        - one input layer
        - `hidden_layers` hidden linear layers, each followed by ReLU
        - one output linear layer followed by TId, implemented as Hardtanh(0, 1)

    Weight and bias initialization:
        coefficient = i + d
        where i is sampled uniformly from {-INT_LIMIT, ..., 0, ..., INT_LIMIT}
        and d is sampled uniformly from [0, 1).
    """

    def __init__(
        self,
        input_width: int,
        hidden_width: int,
        hidden_layers: int,
        output_width: int,
    ) -> None:
        super().__init__()

        if hidden_layers < 1:
            raise ValueError("hidden_layers must be at least 1.")

        layers: list[nn.Module] = []

        # First hidden layer
        first_linear = nn.Linear(input_width, hidden_width)
        self._initialize_linear_layer(first_linear)
        layers.append(first_linear)
        layers.append(nn.ReLU())

        # Remaining hidden layers
        for _ in range(1, hidden_layers):
            hidden_linear = nn.Linear(hidden_width, hidden_width)
            self._initialize_linear_layer(hidden_linear)
            layers.append(hidden_linear)
            layers.append(nn.ReLU())

        self.hidden_layers = nn.Sequential(*layers)

        self.output_layer = nn.Linear(hidden_width, output_width)
        self._initialize_linear_layer(self.output_layer)

    @staticmethod
    def _initialize_linear_layer(layer: nn.Linear) -> None:
        """
        Initialize weights and biases with values of the form i + d,
        where i ~ Uniform({-INT_LIMIT, ..., 0, ..., INT_LIMIT}) and d ~ Uniform([0, 1)).
        """
        with torch.no_grad():
            weight_integer_part = torch.randint(
                low=-INT_LIMIT,
                high=INT_LIMIT + 1,
                size=layer.weight.shape,
                dtype=layer.weight.dtype,
            )
            weight_fractional_part = torch.rand(
                layer.weight.shape,
                dtype=layer.weight.dtype,
            )
            layer.weight.copy_(weight_integer_part + weight_fractional_part)

            bias_integer_part = torch.randint(
                low=-INT_LIMIT,
                high=INT_LIMIT + 1,
                size=layer.bias.shape,
                dtype=layer.bias.dtype,
            )
            bias_fractional_part = torch.rand(
                layer.bias.shape,
                dtype=layer.bias.dtype,
            )
            layer.bias.copy_(bias_integer_part + bias_fractional_part)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.hidden_layers(x)
        y = nn.functional.hardtanh(self.output_layer(y), min_val=0.0, max_val=1.0)
        return y


# ============================================================================
# Experiment utilities
# ============================================================================

def generate_network(spec: NetworkSpec, seed: int, output_path: Path) -> None:
    """
    Generate one random ReLU--TId neural network with the architecture
    specified by `spec`, and export it to ONNX at `output_path`.

    Assumes `output_path` is the actual file path to be written.
    """
    # Reproducibility
    torch.manual_seed(seed)

    model = RandomReLUTIdNetwork(
        input_width=spec.hidden_width,
        hidden_width=spec.hidden_width,
        hidden_layers=spec.hidden_layers,
        output_width=spec.output_width,
    )
    model.eval()

    # Dummy input only for export
    dummy_input = torch.zeros(spec.hidden_width, dtype=torch.float32)

    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )


def build_command(method: MethodConfig, network_path: Path) -> list[str]:
    """
    Build the external command for one method and one network file.
    """
    if method.name == "regional-lattice":
        return [
            str(RELUKA_PATH),
            "-onnx",
            str(network_path),
            "-pwl",
            "-limodsat",
            "-without-lp"
        ]

    if method.name == "regional-lattice-lpcount":
        return [
            str(RELUKA_PATH),
            "-onnx",
            str(network_path),
            "-pwl",
            "-limodsat",
            "-lpcount"
        ]

    if method.name == "compositional":
        return [
            str(RELUKA_PATH),
            "-onnx",
            str(network_path),
            "-zblimodsat",
            "-zbncount"
        ]

    if method.name == "polytwin":
        return [
            str(RELUKA_PATH),
            "-onnx",
            str(network_path)
        ]

    raise ValueError(f"Unknown method name: {method.name}")


def compute_limodsat_complexity(limodsat_path: Path) -> int:
    """
    Compute the total complexity of all formulas encoded in a .limodsat file.

    Rules used:
        - For lines starting with 'Unit' and containing 'Clause':
            * each positive integer in the clause contributes 1
            * each negative integer in the clause contributes 2
        - For any other line starting with 'Unit':
            * contributes 1
    """
    total_complexity = 0

    with limodsat_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()

            if not stripped.startswith("Unit "):
                continue

            if ":: Clause" in stripped:
                # Take everything after the last "::"
                clause_part = stripped.rsplit("::", maxsplit=1)[-1].strip()
                if clause_part:
                    for token in clause_part.split():
                        value = int(token)
                        if value < 0:
                            total_complexity += 2
                        else:
                            total_complexity += 1
            else:
                total_complexity += 1

    return total_complexity


def parse_out_counts(stdout: str) -> dict[str, int]:
    """
    Parse lines like:
        out0: 12
        out1: 45

    Returns:
        {
            "out0": 12,
            "out1": 45,
            ...
        }
    """
    result: dict[str, int] = {}

    pattern = re.compile(r"^\s*(out\d+)\s*:\s*(\d+)\s*$")

    for line in stdout.splitlines():
        match = pattern.match(line)
        if match:
            out_name = match.group(1)
            value = int(match.group(2))
            result[out_name] = value

    return result


def count_pwl_regions(pwl_path: Path) -> int:
    """
    Count how many regions occur in the .pwl file.

    By the current .pwl format, each region is represented by one line
    starting with 'p '.
    """
    count = 0

    with pwl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("p "):
                count += 1

    return count


def parse_regional_lattice_output(
    network_path: Path,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    lattice_failures_by_output = parse_out_counts(stdout)

    base_stem = network_path.stem
    parent_dir = network_path.parent

    pwl_path = parent_dir / f"{base_stem}_0.pwl"
    limodsat_path = parent_dir / f"{base_stem}_0.limodsat"

    result: dict[str, Any] = {
        "regional_lattice_failures": lattice_failures_by_output.get("out0"),
        "regional_lattice_num_regions": None,
        "regional_lattice_limodsat_total_complexity": None,
    }

    if pwl_path.exists():
        result["regional_lattice_num_regions"] = count_pwl_regions(pwl_path)

    if limodsat_path.exists():
        result["regional_lattice_limodsat_total_complexity"] = compute_limodsat_complexity(
            limodsat_path
        )

    return result


def parse_compositional_output(
    network_path: Path,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    pattern = re.compile(r"^\s*neuron_count:\s*(\d+)\s*$")

    neuron_count = None

    for line in stdout.splitlines():
        match = pattern.match(line)
        if match:
            neuron_count = int(match.group(1))
            break

    base_stem = network_path.stem
    parent_dir = network_path.parent

    limodsat_path = parent_dir / f"{base_stem}_0.limodsat"

    result: dict[str, Any] = {
        "compositional_equivalent_network_num_neurons": neuron_count,
        "compositional_limodsat_total_complexity": None,
    }

    if limodsat_path.exists():
        result["compositional_limodsat_total_complexity"] = compute_limodsat_complexity(
            limodsat_path
        )

    return result


def parse_polytwin_output(
    network_path: Path,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    base_stem = network_path.stem
    parent_dir = network_path.parent

    limodsat_path = parent_dir / f"{base_stem}_0.limodsat"

    result: dict[str, Any] = {
        "polytwin_limodsat_total_complexity": None,
    }

    if limodsat_path.exists():
        result["polytwin_limodsat_total_complexity"] = compute_limodsat_complexity(
            limodsat_path
        )

    return result


def parse_method_output(
    method: MethodConfig,
    network_path: Path,
    stdout: str,
    stderr: str,
) -> dict[str, Any]:
    if method.name == "regional-lattice" or method.name == "regional-lattice-lpcount":
        return parse_regional_lattice_output(network_path, stdout, stderr)

    if method.name == "compositional":
        return parse_compositional_output(network_path, stdout, stderr)

    if method.name == "polytwin":
        return parse_polytwin_output(network_path, stdout, stderr)

    raise ValueError(f"Unknown method name: {method.name}")


# ============================================================================
# Core utilities
# ============================================================================

def ensure_directories() -> None:
    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    NETWORKS_DIR.mkdir(parents=True, exist_ok=True)
    if SAVE_RAW_LOGS:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)


def iter_network_specs() -> Iterable[NetworkSpec]:
    for hidden_layers in HIDDEN_LAYER_COUNTS:
        for hidden_width in HIDDEN_LAYER_WIDTHS:
            for output_width in OUTPUT_LAYER_WIDTHS:
                yield NetworkSpec(
                    hidden_layers=hidden_layers,
                    hidden_width=hidden_width,
                    output_width=output_width,
                )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_network_filename(spec: NetworkSpec, run_index: int, seed: int) -> str:
    return (
        f"nn"
        f"_hidlayers{spec.hidden_layers}"
        f"_hidwidth{spec.hidden_width}"
        f"_out{spec.output_width}"
        f"_run{run_index}"
        f"_seed{seed}.onnx"
    )


def make_log_prefix(method: str, spec: NetworkSpec, run_index: int, seed: int) -> str:
    return (
        f"{method}"
        f"_hidlayers{spec.hidden_layers}"
        f"_hidwidth{spec.hidden_width}"
        f"_out{spec.output_width}"
        f"_run{run_index}"
        f"_seed{seed}"
    )


def shell_join(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def run_command(command: list[str], timeout_seconds: Optional[float]) -> ExecutionMetrics:
    """
    Run one external command and measure:
        - wall-clock time
        - user CPU time of child processes
        - system CPU time of child processes

    Uses resource.RUSAGE_CHILDREN, so it is intended for Unix-like systems.
    """
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        timed_out = False
        stdout = completed.stdout
        stderr = completed.stderr
        returncode = completed.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout if exc.stdout is not None else ""
        stderr = exc.stderr if exc.stderr is not None else ""
        returncode = -1

    t1 = time.perf_counter()
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)

    user_cpu_sec = usage_after.ru_utime - usage_before.ru_utime
    system_cpu_sec = usage_after.ru_stime - usage_before.ru_stime

    return ExecutionMetrics(
        wall_time_sec=t1 - t0,
        user_cpu_sec=user_cpu_sec,
        system_cpu_sec=system_cpu_sec,
        returncode=returncode,
        timed_out=timed_out,
        stdout=stdout,
        stderr=stderr,
    )


def save_raw_logs(
    method_name: str,
    spec: NetworkSpec,
    run_index: int,
    seed: int,
    stdout: str,
    stderr: str,
) -> None:
    if not SAVE_RAW_LOGS:
        return

    prefix = make_log_prefix(method_name, spec, run_index, seed)
    (LOGS_DIR / f"{prefix}.stdout.txt").write_text(stdout, encoding="utf-8")
    (LOGS_DIR / f"{prefix}.stderr.txt").write_text(stderr, encoding="utf-8")


def default_metrics_for_method(method_name: str) -> dict[str, Any]:
    if method_name == "regional-lattice" or method_name == "regional-lattice-lpcount":
        return {
            "regional_lattice_command": None,
            "regional_lattice_returncode": None,
            "regional_lattice_timed_out": None,
            "regional_lattice_status": None,
            "regional_lattice_error_message": None,
            "regional_lattice_wall_time_sec": None,
            "regional_lattice_user_cpu_sec": None,
            "regional_lattice_system_cpu_sec": None,
            "regional_lattice_failures": None,
            "regional_lattice_num_regions": None,
            "regional_lattice_limodsat_total_complexity": None,
        }

    if method_name == "compositional":
        return {
            "compositional_command": None,
            "compositional_returncode": None,
            "compositional_timed_out": None,
            "compositional_status": None,
            "compositional_error_message": None,
            "compositional_wall_time_sec": None,
            "compositional_user_cpu_sec": None,
            "compositional_system_cpu_sec": None,
            "compositional_equivalent_network_num_neurons": None,
            "compositional_limodsat_total_complexity": None,
        }

    if method_name == "polytwin":
        return {
            "polytwin_command": None,
            "polytwin_returncode": None,
            "polytwin_timed_out": None,
            "polytwin_status": None,
            "polytwin_error_message": None,
            "polytwin_wall_time_sec": None,
            "polytwin_user_cpu_sec": None,
            "polytwin_system_cpu_sec": None,
            "polytwin_limodsat_total_complexity": None,
        }

    raise ValueError(f"Unknown method name: {method_name}")


def append_result_row(csv_path: Path, row: ResultRow) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    row_dict = asdict(row)
    write_header = not csv_path.exists()

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row_dict)


# ============================================================================
# Experiment loop
# ============================================================================

def run_one_method_for_row(
    method: MethodConfig,
    spec: NetworkSpec,
    run_index: int,
    seed: int,
    network_path: Path,
) -> dict[str, Any]:
    command = build_command(method, network_path)
    command_str = shell_join(command)

    metrics = run_command(command, TIMEOUT_SECONDS)
    save_raw_logs(method.name, spec, run_index, seed, metrics.stdout, metrics.stderr)

    result = default_metrics_for_method(method.name)

    if method.name == "regional-lattice" or method.name == "regional-lattice-lpcount":
        prefix = "regional_lattice"
    else:
        prefix = method.name

    result[f"{prefix}_command"] = command_str
    result[f"{prefix}_returncode"] = metrics.returncode
    result[f"{prefix}_timed_out"] = metrics.timed_out
    result[f"{prefix}_wall_time_sec"] = metrics.wall_time_sec
    result[f"{prefix}_user_cpu_sec"] = metrics.user_cpu_sec
    result[f"{prefix}_system_cpu_sec"] = metrics.system_cpu_sec

    status = "ok"
    error_message = ""

    if metrics.timed_out:
        status = "timeout"
        error_message = f"Timed out after {TIMEOUT_SECONDS} seconds."
    elif metrics.returncode != 0:
        status = "error"
        error_message = f"Process exited with return code {metrics.returncode}."

    result[f"{prefix}_status"] = status
    result[f"{prefix}_error_message"] = error_message

    if status == "ok":
        parsed = parse_method_output(method, network_path, metrics.stdout, metrics.stderr)
        result.update(parsed)

    base_stem = network_path.stem
    parent_dir = network_path.parent
    Path(parent_dir/f"{base_stem}_0.limodsat").unlink()
    if method.name == "regional-lattice" or method.name == "regional-lattice-lpcount":
        Path(parent_dir/f"{base_stem}_0.pwl").unlink()

    return result


def run_experiments() -> None:
    random.seed(GLOBAL_RANDOM_SEED)
    ensure_directories()

    enabled_method_configs: list[MethodConfig] = []
    for method_name in ENABLED_METHODS:
        if method_name not in METHOD_CONFIGS:
            raise ValueError(f"Unknown method name: {method_name}")
        enabled_method_configs.append(METHOD_CONFIGS[method_name])

    for spec in iter_network_specs():
        for run_index in range(REPETITIONS_PER_CONFIGURATION):
            # Derive a reproducible per-instance seed.
            seed = random.randint(0, 2**31 - 1)

            network_filename = make_network_filename(spec, run_index, seed)
            network_path = NETWORKS_DIR / network_filename

            # Generate the network once; reuse it across all selected methods.
            try:
                generate_network(spec, seed, network_path)
            except Exception as exc:  # noqa: BLE001
                msg = (
                    f"[ERROR] Failed to generate network "
                    f"(spec={spec}, run_index={run_index}, seed={seed}): {exc}"
                )
                print(msg, file=sys.stderr)
                if STOP_ON_ERROR:
                    raise
                continue

            base_row = {
                "timestamp_utc": utc_now_iso(),
                "run_index": run_index,
                "seed": seed,
                "hidden_layers": spec.hidden_layers,
                "hidden_width": spec.hidden_width,
                "output_width": spec.output_width,
                "network_path": str(network_path),
            }

            for method in enabled_method_configs:
                base_row.update(default_metrics_for_method(method.name))

            print(f"[RUN] spec={spec}, run_index={run_index}, seed={seed}", flush=True)

            for method in enabled_method_configs:
                method_result = run_one_method_for_row(
                method=method,
                    spec=spec,
                    run_index=run_index,
                    seed=seed,
                    network_path=network_path,
                )
                base_row.update(method_result)

            row = ResultRow(**base_row)
            append_result_row(RESULTS_CSV, row)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    run_experiments()
