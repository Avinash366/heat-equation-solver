# Parallel Heat Diffusion Solver

ECE 6360 project comparing sequential CPU, parallel CPU and CUDA GPU implementations of two-dimensional heat diffusion.

## Current results

Measured on the same RTX 3050 Laptop GPU (4 GiB) laptop in Release on December 5, 2026: double precision, 100 time steps, seven measured runs per solver/grid. Parallel CPU versions used **8 threads on a CPU with 20 logical processors**. AC power was online and Windows reported Turbo before and after the run.

Median simulation time in milliseconds:

| Grid | Sequential CPU | OpenMP (8) | C++ threads (8) | Flat-array OpenMP (8) | CUDA simulation |
|---|---:|---:|---:|---:|---:|
| 500 × 500 | 23.65 | 4.95 | 9.00 | 3.92 | 2.5810 |
| 1000 × 1000 | 95.87 | 15.42 | 24.05 | 13.96 | 9.6845 |
| 1500 × 1500 | 244.18 | 72.17 | 88.39 | 68.70 | 22.1323 |

CUDA solve time includes device allocation, transfers, computation and cleanup:

| Grid | CUDA event interval (ms) | CUDA solve (ms) | Solve speedup vs sequential | Solve speedup vs fastest tested CPU |
|---|---:|---:|---:|---:|
| 500 × 500 | 2.564064 | 3.8421 | 6.16× | 1.02× |
| 1000 × 1000 | 9.660416 | 12.8895 | 7.44× | 1.08× |
| 1500 × 1500 | 22.108095 | 28.2832 | 8.63× | 2.43× |

CUDA solve had a lower median than every tested CPU version at all three sizes. At 500 × 500, its 3.8421 ms versus flat-array OpenMP’s 3.92 ms is within the observed run-to-run variation; it is not a decisive performance advantage. These results compare the tested 8-thread CPU configurations, not a tuned 20-thread sweep.

![Current CPU and CUDA runtimes](results/rtx3050_d2d_steady_20261205/cuda_benchmark_comparison.png)

[Speedup graph](results/rtx3050_d2d_steady_20261205/cuda_speedup.png) · [105 raw samples](results/rtx3050_d2d_steady_20261205/raw.csv) · [Summary statistics](results/rtx3050_d2d_steady_20261205/summary.csv) · [Hardware/build/power metadata and hashes](results/rtx3050_d2d_steady_20261205/metadata.json)

## Numerical model and implementations

The default grid is 1000 × 1000 with 100 steps. Cells start at 20 degrees, except the center at 100; outer edges remain fixed at 20. Each interior cell uses its four neighbors from the previous step:

```text
T_next[row][col] = 0.25 × (above + below + left + right)
```

This explicit two-dimensional heat stencil uses diffusion factor αΔt/Δx² = 0.25. Separate current/next buffers are swapped after each step. Every solver uses double precision and the same addition order.

| Source | Implementation |
|---|---|
| [heat_sequential.cpp](src/heat_sequential.cpp) | One CPU thread, vector of rows |
| [heat_openmp.cpp](src/heat_openmp.cpp) | OpenMP row parallelism |
| [heat_threads.cpp](src/heat_threads.cpp) | Persistent C++ workers and a reusable barrier; writes `heat_output.csv` |
| [heat_optimized.cpp](src/heat_optimized.cpp) | Flat contiguous grid with OpenMP |
| [heat_cuda.cu](src/heat_cuda.cu) | Flat device grids, 32 × 8 thread blocks, one kernel per step |

CUDA uploads the initial grid once and clones the second buffer device-to-device. Every interior destination cell is overwritten before it is read; boundaries stay fixed. Fast math is disabled. Checksums and center temperatures provide quick checks; CUDA also compares every cell with a scalar CPU reference.

## Build and run

The measured Windows build used Visual Studio 2026/MSVC 19.51.36260, CUDA 13.5.37 and CMake 4.4.3. The project requires CMake 3.18 or newer; this generator needs a version supporting Visual Studio 2026. Install the C++ desktop tools and CUDA integration. Python runs benchmarks; `python -m pip install matplotlib` supplies the graph dependencies.

```powershell
cmake -S . -B build-cuda -G "Visual Studio 18 2026" -A x64 -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --config Release
```

Architecture 86 targets the RTX 3050. Select the appropriate architecture for other GPUs. If Windows reports a path-length error, choose a shorter writable build directory with `-B` and use it in subsequent commands.

CPU programs accept `[grid_size] [time_steps] [threads]`; defaults are 1000 and 100, with automatic thread selection when omitted. CUDA accepts `[grid_size] [time_steps] [--verify] [--output path]`. Grid size must be at least 3; steps must be nonnegative.

```powershell
.\build-cuda\Release\heat_sequential.exe 1000 100
.\build-cuda\Release\heat_openmp.exe 1000 100 8
.\build-cuda\Release\heat_threads.exe 1000 100 8
.\build-cuda\Release\heat_optimized.exe 1000 100 8
.\build-cuda\Release\heat_cuda.exe 1000 100 --verify
.\build-cuda\Release\heat_cuda.exe 1000 100 --output heat_cuda_output.csv
```

CUDA output uses 17 significant digits and is written after timing. CPU-only builds can use `-DHEAT_ENABLE_CUDA=OFF` in a separate build directory; CPU targets also remain available when no CUDA compiler is found.

## Correctness

**All 48 full-grid self-tests passed with zero observed maximum absolute error.** Tests cover zero/odd/even steps, tiny grids, partial blocks and asymmetric initial fields, plus analytic 3 × 3 and 5 × 5 checks. They enforce finite values, fixed boundaries and temperatures in range, with absolute tolerance `1e-12`. All three benchmark sizes also passed full-grid CPU-reference verification with zero observed error.

```powershell
ctest --test-dir build-cuda -C Release --output-on-failure
.\build-cuda\Release\heat_cuda.exe --self-test
```

[Self-test log](results/rtx3050_d2d_steady_20261205/selftest.log) · [Benchmark correctness log](results/rtx3050_d2d_steady_20261205/correctness.log)

## Benchmark method and timing

The run used one discarded warmup per solver/grid, seven measured repetitions, and solver order shuffled with a recorded seed. Reported speedups are ratios of medians from the same run. CPU times retain the programs’ 0.01 ms printed precision. Checksum/file output and verification occur after timing.

| Metric | Timed work |
|---|---|
| CPU simulation | Update loop; C++ threads also includes worker creation/join |
| CUDA simulation | Host launch loop, error checks and final synchronization; excludes allocation/transfers |
| CUDA event interval | Events around the launch loop; may include gaps between host launches |
| CUDA solve | Both device allocations, one H2D input copy, one D2D buffer clone, simulation, one D2H result copy and both frees |

Host grid/event preparation, context startup and kernel preload are outside CUDA solve timing. Solve is allocation/copy-inclusive, not whole-process startup time. Windows power checks do not continuously control clocks, temperature or background load.

To collect another run without overwriting the saved measurements:

```powershell
python run_cuda_benchmarks.py --build-dir build-cuda/Release --output-dir results/new_run
python plot_cuda_benchmarks.py results/new_run/summary.csv
```

The runner saves raw samples, summary statistics, metadata/provenance and correctness logs, and protects existing results unless `--overwrite` is explicit.

## Earlier measurements

[Measurement history](results/README.md) contains the earlier RTX baseline, the diagnostic run with a power-mode change, the paired GPU-copy comparison and the Intel laptop results. Original CPU sources, raw historical data and graphs are preserved.

The [original project presentation](deliverables/heat_diffusion_project_presentation.pptx) predates the CUDA results.
