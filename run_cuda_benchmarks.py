"""Measure the unchanged CPU solvers and CUDA solver on this computer.

Example: python run_cuda_benchmarks.py --build-dir build-cuda/Release
Only standard-library modules are required. Historical result files are untouched.
"""

import argparse
import csv
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import sys
import time


VERSIONS = ("heat_sequential", "heat_openmp", "heat_threads", "heat_optimized", "heat_cuda")
RAW_FIELDS = ("order", "version", "grid_size", "steps", "threads", "run",
              "simulation_ms", "kernel_ms", "solve_ms", "checksum", "center")
SUMMARY_FIELDS = ("version", "grid_size", "steps", "threads", "runs", "metric",
                  "median_ms", "mean_ms", "stdev_ms", "min_ms", "max_ms")
NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"


def capture(command, cwd=None, timeout=300):
    result = subprocess.run([str(x) for x in command], cwd=cwd, capture_output=True,
                            text=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(map(str, command))}\n"
                           f"{result.stdout}\n{result.stderr}")
    return result.stdout


def optional_capture(command):
    try:
        return capture(command, timeout=30).strip()
    except (OSError, subprocess.SubprocessError, RuntimeError) as error:
        return f"unavailable: {error}"


def number_field(output, label):
    match = re.search(r"^" + re.escape(label) + r"\s*" + NUMBER + r"(?:\s|$)", output, re.M)
    if not match:
        raise RuntimeError(f"Missing numeric field {label!r} in output:\n{output}")
    value = float(match.group(1))
    if not math.isfinite(value):
        raise RuntimeError(f"Non-finite value for {label}")
    return value


def parse_output(output, cuda):
    values = {"simulation_ms": number_field(output, "Simulation time:"),
              "checksum": number_field(output, "Grid checksum:")}
    match = re.search(r"^Center temperature after \d+ steps:\s*" + NUMBER, output, re.M)
    if not match or not math.isfinite(float(match.group(1))):
        raise RuntimeError("Missing or non-finite center temperature")
    values["center"] = float(match.group(1))
    values["kernel_ms"] = number_field(output, "GPU kernel time:") if cuda else ""
    values["solve_ms"] = number_field(output, "GPU solve time:") if cuda else ""
    for metric in ("simulation_ms", "kernel_ms", "solve_ms"):
        if values[metric] != "" and values[metric] < 0:
            raise RuntimeError(f"Negative time: {metric}")
    return values


def compiler_evidence(build_root, cache_values):
    """Read CMake's generated compiler records without executing CMake code."""
    version = ".".join(cache_values.get(f"CMAKE_CACHE_{part}_VERSION", "")
                       for part in ("MAJOR", "MINOR", "PATCH"))
    evidence = {}
    for language in ("CXX", "CUDA"):
        path = build_root / "CMakeFiles" / version / f"CMake{language}Compiler.cmake"
        if not path.is_file():
            evidence[language.lower()] = {"info_file": str(path), "status": "not found"}
            continue
        values = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = re.match(r'^\s*set\((CMAKE_[A-Z0-9_]+)\s+(?:"([^"\n]*)"|([^\s)]+))\s*\)', line)
            if match:
                values[match.group(1)] = match.group(2) if match.group(2) is not None else match.group(3)
        prefix = f"CMAKE_{language}_"
        evidence[language.lower()] = {
            "info_file": str(path), "compiler": values.get(prefix + "COMPILER", ""),
            "id": values.get(prefix + "COMPILER_ID", ""),
            "version": values.get(prefix + "COMPILER_VERSION", ""),
            "host_compiler": values.get(prefix + "HOST_COMPILER", ""),
            "host_id": values.get(prefix + "HOST_COMPILER_ID", ""),
            "host_version": values.get(prefix + "HOST_COMPILER_VERSION", ""),
            "simulate_id": values.get(prefix + "SIMULATE_ID", ""),
            "simulate_version": values.get(prefix + "SIMULATE_VERSION", ""),
        }
    return evidence


def release_evidence(build_dir):
    build_dir = Path(build_dir).resolve()
    for parent in (build_dir, *build_dir.parents):
        cache = parent / "CMakeCache.txt"
        if not cache.is_file():
            continue
        values = {}
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            match = re.match(r"([^:#=]+):[^=]+=(.*)", line)
            if match:
                values[match.group(1)] = match.group(2)
        multi = values.get("CMAKE_CONFIGURATION_TYPES", "")
        if multi:
            if build_dir.name.lower() != "release" or "Release" not in multi.split(";"):
                raise RuntimeError("For a multi-configuration build, --build-dir must be its Release directory")
        elif values.get("CMAKE_BUILD_TYPE", "").lower() != "release":
            raise RuntimeError("CMakeCache.txt does not identify a Release build")
        keys = ("CMAKE_GENERATOR", "CMAKE_BUILD_TYPE", "CMAKE_CONFIGURATION_TYPES",
                "CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_ARCHITECTURES",
                "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CUDA_FLAGS",
                "CMAKE_CUDA_FLAGS_RELEASE", "CMAKE_HOME_DIRECTORY")
        return {"cache_path": str(cache), "configuration": "Release",
                "cmake_cache": {key: values.get(key, "") for key in keys},
                "compiler_info": compiler_evidence(parent, values),
                "note": "Release configuration inferred from CMake cache and executable directory; rebuild after changing sources."}
    raise RuntimeError("No CMakeCache.txt found above the executable directory; build with CMake in Release first")


def collect_provenance(build_dir, build=None):
    """Hash present binaries and inputs; usable to supplement an existing run.

    Hashes describe files at collection time. They do not independently establish
    whether sources have changed since an earlier build or measurement.
    """
    build_dir = Path(build_dir).resolve()
    build = release_evidence(build_dir) if build is None else build
    source_root_text = build["cmake_cache"].get("CMAKE_HOME_DIRECTORY", "")
    if not source_root_text:
        raise RuntimeError("CMake cache does not identify the source directory")
    source_root = Path(source_root_text).resolve()
    suffix = ".exe" if os.name == "nt" else ""
    def file_record(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    source_files = [source_root / "CMakeLists.txt"]
    source_files.extend(sorted(path for path in (source_root / "src").rglob("*")
                               if path.is_file() and path.suffix.lower() in (".cpp", ".cu", ".hpp")))
    return {
        "collected_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hash_algorithm": "SHA256", "source_root": str(source_root),
        "executables": {version: file_record(build_dir / (version + suffix)) for version in VERSIONS},
        "sources": {str(path.relative_to(source_root)).replace("\\", "/"): file_record(path)
                    for path in source_files},
        "note": "Hashes describe files present at collection time; retain unchanged inputs and binaries to reproduce these measurements.",
    }


def power_status():
    if os.name != "nt":
        return {"ac_line_status": "unknown", "active_scheme": "unknown"}
    class SystemPowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
    status = SystemPowerStatus()
    result = {"ac_line_status": "unknown"}
    try:
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            result.update(ac_line_status={0: "offline", 1: "online"}.get(status.ACLineStatus, "unknown"),
                          battery_percent=None if status.BatteryLifePercent == 255 else status.BatteryLifePercent)
    except (AttributeError, OSError):
        pass
    result["active_scheme"] = optional_capture(["powercfg", "/getactivescheme"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True, help="Directory containing Release executables")
    parser.add_argument("--output-dir", type=Path, default=Path("results/rtx3050"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 1000, 1500])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=6360)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if any(size < 3 for size in args.sizes) or len(set(args.sizes)) != len(args.sizes):
        parser.error("grid sizes must be distinct integers >= 3")
    if args.steps < 1 or args.runs < 2 or args.threads < 1 or args.warmups < 1:
        parser.error("steps, threads and warmups must be >= 1; runs must be >= 2")
    if any(size - 2 < args.threads for size in args.sizes):
        parser.error("each grid must have at least as many interior rows as requested CPU threads")
    args.build_dir = args.build_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    suffix = ".exe" if os.name == "nt" else ""
    executables = {version: args.build_dir / (version + suffix) for version in VERSIONS}
    for path in executables.values():
        if not path.is_file():
            raise RuntimeError(f"Executable not found: {path}")
    build = release_evidence(args.build_dir)
    outputs = [args.output_dir / name for name in ("raw.csv", "summary.csv", "metadata.json", "correctness.log")]
    if not args.overwrite and any(path.exists() for path in outputs):
        raise RuntimeError("Results already exist; choose a new --output-dir or explicitly pass --overwrite")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scratch = args.output_dir / "scratch"
    scratch.mkdir(exist_ok=True)
    if (scratch / "heat_output.csv").exists():
        raise RuntimeError(f"Refusing to overwrite an existing scratch grid: {scratch / 'heat_output.csv'}")
    metadata = {"status": "running", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "platform": platform.platform(), "python": sys.version,
                "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor() or "unknown"),
                "logical_processors": os.cpu_count(), "gpu": optional_capture([
                    "nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap", "--format=csv"]),
                "cuda_compiler": optional_capture(["nvcc", "--version"]),
                "cmake": optional_capture(["cmake", "--version"]), "build": build,
                "provenance": collect_provenance(args.build_dir, build),
                "power_before": power_status(),
                "settings": {"sizes": args.sizes, "steps": args.steps, "threads": args.threads,
                             "runs": args.runs, "warmups_per_solver_and_size": args.warmups,
                             "seed": args.seed, "build_dir": str(args.build_dir)},
                "precision": "double", "ordering": "seeded shuffle for every grid and repetition",
                "timing_scopes": {
                    "simulation_ms": "CPU timed simulation loop (threads includes worker creation/join); CUDA host launch loop plus device synchronization; initialization, validation, checksum and output excluded",
                    "kernel_ms": "CUDA event elapsed time around the launch loop; may include idle gaps between host launches",
                    "solve_ms": "CUDA device allocation, one host-to-device input copy, one device-to-device buffer copy, simulation, final device-to-host copy and freeing; excludes host initialization, context warmup and module preload"},
                "rounding": "Legacy CPU programs print times to 0.01 ms, center to 0.01 degrees, checksum to 0.000001"}
    metadata_path = args.output_dir / "metadata.json"
    def save_metadata():
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    save_metadata()
    rows = []
    started = time.monotonic()
    rng = random.Random(args.seed)
    def execute(version, size, verify=False):
        command = [executables[version], str(size), str(args.steps)]
        if version == "heat_cuda":
            if verify:
                command.append("--verify")
        else:
            command.append(str(args.threads))
        output = capture(command, cwd=scratch)
        grid_output = scratch / "heat_output.csv"
        if version == "heat_threads" and grid_output.is_file():
            grid_output.unlink()
        return output
    try:
        with (args.output_dir / "correctness.log").open("w", encoding="utf-8") as log:
            for size in args.sizes:
                output = execute("heat_cuda", size, verify=True)
                log.write(f"$ heat_cuda {size} {args.steps} --verify\n{output}\n")
                log.flush()
                if not re.search(r"^Verification:\s*PASS\s*$", output, re.M):
                    raise RuntimeError(f"Full-grid CUDA reference verification did not pass for size {size}")
        with (args.output_dir / "raw.csv").open("w", newline="", encoding="utf-8") as raw_file:
            writer = csv.DictWriter(raw_file, fieldnames=RAW_FIELDS)
            writer.writeheader()
            order = 0
            for size in args.sizes:
                print(f"Grid {size}: verifying done; {args.warmups} discarded warmup(s) per solver", flush=True)
                for _ in range(args.warmups):
                    warm_order = list(VERSIONS)
                    rng.shuffle(warm_order)
                    for version in warm_order:
                        parse_output(execute(version, size), version == "heat_cuda")
                reference = None
                for run in range(1, args.runs + 1):
                    versions = list(VERSIONS)
                    rng.shuffle(versions)
                    for version in versions:
                        values = parse_output(execute(version, size), version == "heat_cuda")
                        if reference is None:
                            reference = values
                        elif not (math.isclose(values["checksum"], reference["checksum"], rel_tol=1e-12, abs_tol=1.1e-6)
                                  and abs(values["center"] - reference["center"]) <= 0.006):
                            raise RuntimeError(f"Printed checksum/center mismatch for {version}, grid {size}, run {run}")
                        order += 1
                        row = {"order": order, "version": version, "grid_size": size,
                               "steps": args.steps, "threads": (1 if version == "heat_sequential" else
                                   (0 if version == "heat_cuda" else args.threads)), "run": run, **values}
                        writer.writerow(row)
                        raw_file.flush()
                        rows.append(row)
                    print(f"  Completed repetition {run}/{args.runs}", flush=True)
        with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as summary_file:
            writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            for size in args.sizes:
                for version in VERSIONS:
                    subset = [row for row in rows if row["grid_size"] == size and row["version"] == version]
                    for metric in ("simulation_ms", "kernel_ms", "solve_ms"):
                        values = [row[metric] for row in subset if row[metric] != ""]
                        if not values:
                            continue
                        writer.writerow({"version": version, "grid_size": size, "steps": args.steps,
                                         "threads": subset[0]["threads"], "runs": len(values), "metric": metric,
                                         "median_ms": statistics.median(values), "mean_ms": statistics.mean(values),
                                         "stdev_ms": statistics.stdev(values), "min_ms": min(values), "max_ms": max(values)})
        metadata.update(status="completed", completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        elapsed_seconds=time.monotonic() - started, measured_runs=len(rows), power_after=power_status())
        save_metadata()
        print(f"Saved {len(rows)} measured runs and summary to {args.output_dir}", flush=True)
    except Exception as error:
        metadata.update(status="failed", error=str(error), measured_runs=len(rows))
        save_metadata()
        raise


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        sys.exit(1)
