# Measurement history

[Current results, build and correctness instructions](../README.md) are in the main README.

## Measurement sets

| Set | Context | Files |
|---|---|---|
| Current RTX 3050 | D2D initialization; December 5, 2026; Turbo sampled before/after; 105 full-run samples | [Summary](rtx3050_d2d_steady_20261205/summary.csv), [raw samples](rtx3050_d2d_steady_20261205/raw.csv), [metadata](rtx3050_d2d_steady_20261205/metadata.json) |
| First D2D attempt | Diagnostic only: Turbo before and Silent after; excluded from current performance claims | [Run notes](rtx3050_d2d_20261205/run_notes.json), [raw samples](rtx3050_d2d_20261205/raw.csv), [metadata](rtx3050_d2d_20261205/metadata.json) |
| Previous RTX 3050 | Two host-to-device input copies; December 4, 2026; 105 samples | [Summary](rtx3050/summary.csv), [raw samples](rtx3050/raw.csv), [metadata](rtx3050/metadata.json) |
| Earlier Intel Arc 130V laptop | CPU Release and thread-scaling experiments; different machine | [Release data](../release_benchmarks.csv), [thread scaling](../thread_scaling.csv) |

Compare CPU and GPU using the same machine, run and timing scope. Clocks, temperature and background work can vary between series.

## Paired GPU-copy comparison

A separate comparison alternated the verified old and new GPU executables in seven adjacent pairs per grid, switching which version ran first. Each executable had one discarded warmup per grid. This added 42 measurements; it does not reuse the old CPU baselines. Windows reported Turbo before, after each grid and after the paired run. The table gives ratios of the separately measured medians.

| Grid | Previous two-H2D solve (ms) | New H2D + D2D solve (ms) | Observed reduction |
|---|---:|---:|---:|
| 500 × 500 | 4.1573 | 3.8690 | 6.9% |
| 1000 × 1000 | 13.8559 | 12.7798 | 7.8% |
| 1500 × 1500 | 28.7344 | 27.5695 | 4.1% |

These reductions describe this short paired run. CPU/GPU clocks, temperature, OEM operating mode and background work can still vary despite matching sampled Windows power schemes. Seven pairs and overlapping timing ranges do not establish a statistically significant or guaranteed transfer-only gain. Copy changes occur outside the simulation interval, so variation in kernel/simulation timings is not attributed to this optimization.

[Paired raw samples](rtx3050_d2d_steady_20261205/paired_raw.csv) · [Paired summary](rtx3050_d2d_steady_20261205/paired_summary.csv) · [Method, power checkpoints and executable hashes](rtx3050_d2d_steady_20261205/paired_metadata.json)

## Earlier RTX 3050 baseline — two H2D input copies

This preserved baseline used two host-to-device input transfers. Current source uses the device-to-device initialization described in the main README.

This run completed on December 4, 2026 at approximately 11:21 p.m. Central Standard Time (December 5, 05:21 UTC). All five programs ran on this same Windows 11 laptop in Release, with 100 time steps, seven measured runs per solver/grid and 8 threads for the parallel CPU versions: 105 measured runs total. AC power was online and the active Windows power scheme was **Turbo** both before and after the run.

Hardware and build details: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB GPU memory, compute capability 8.6, driver 616.56; CPU reported as `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`, with 20 logical processors. The build used CUDA 13.5.37, MSVC 19.51.36260 and CMake 4.4.3, `/O2` CPU Release optimization and CUDA architecture 86. Full recorded settings are in [metadata.json](rtx3050/metadata.json).

The registered CUDA numerical test passed all 48 full-grid cases with maximum absolute error **0** against the scalar reference. Full-grid `--verify` also passed for all three benchmark workloads, again reporting maximum absolute and RMS errors of **0**, fixed boundaries, finite values and temperatures within range. See [selftest.log](rtx3050/selftest.log) and [correctness.log](rtx3050/correctness.log). The unchanged CPU executables' printed checksums and center temperatures agreed with the CUDA output within their printed precision throughout the measured run.

Median simulation times, in milliseconds:

| Grid size | Sequential CPU | OpenMP (8) | C++ threads (8) | Flat-array OpenMP (8) | CUDA simulation | CUDA simulation speedup vs sequential |
|---|---:|---:|---:|---:|---:|---:|
| 500 × 500 | 23.39 | 5.01 | 9.46 | 4.02 | 2.5991 | 9.00× |
| 1000 × 1000 | 105.77 | 15.90 | 25.54 | 15.12 | 9.5371 | 11.09× |
| 1500 × 1500 | 243.39 | 72.76 | 91.08 | 65.56 | 21.3432 | 11.40× |

CUDA event and allocation/copy-inclusive results use the same seven runs. Every speedup below divides the corresponding sequential CPU simulation median above by the named CUDA median:

| Grid size | CUDA event interval (ms) | Event-interval speedup | CUDA solve incl. allocation/copies (ms) | Solve speedup |
|---|---:|---:|---:|---:|
| 500 × 500 | 2.580960 | 9.06× | 4.1088 | 5.69× |
| 1000 × 1000 | 9.517216 | 11.11× | 13.7944 | 7.67× |
| 1500 × 1500 | 21.324257 | 11.41× | 28.5450 | 8.53× |

CUDA simulation was faster than all four CPU simulation intervals in this run. Including GPU allocation, transfers and cleanup changes the comparison with the fastest parallel CPU implementation: at 500 × 500, CUDA solve's 4.1088 ms median was slightly slower than flat-array OpenMP's 4.02 ms median, a small difference relative to the observed variation between runs. At 1000 × 1000, CUDA solve was 1.10× faster than flat-array OpenMP; at 1500 × 1500 it was 2.30× faster. These same-machine medians describe this workload and power state; the sequential speedup figures should not be read as speedups over the best CPU version.

![Fresh same-laptop CPU and CUDA runtimes](rtx3050/cuda_benchmark_comparison.png)

![Fresh same-laptop CPU and CUDA speedups](rtx3050/cuda_speedup.png)

Sources: [all 105 measured samples](rtx3050/raw.csv), [summary statistics](rtx3050/summary.csv), [hardware/build/power metadata](rtx3050/metadata.json), [full-grid benchmark verification](rtx3050/correctness.log), and [CUDA numerical self-test](rtx3050/selftest.log).

## Earlier CPU visualizations

Run the legacy commands below from the project root. Their outputs overwrite historical files; use a separate project copy to preserve those measurements.

Run `heat_threads.exe` to create `heat_output.csv`, then create the heatmap with:

```powershell
python visualize.py
```

The script saves `heatmap.png`. The historical `run_benchmarks.ps1` benchmarks the four CPU versions using executables in `build`, and writes `release_benchmarks.csv`. Its charts are generated with `python benchmark_plot.py` (all grid sizes) and `python release_benchmark_plot.py` (1000 × 1000 comparison). These legacy scripts overwrite the historical files they produce; run them in a project copy if you want to retain the original results. Use `run_cuda_benchmarks.py` for new same-laptop CPU/GPU comparisons.

## Historical Release benchmark results — Intel Arc laptop

These preserved measurements were collected on the earlier project computer with an Intel Arc 130V GPU, using a Release build, a 1000 × 1000 grid, 100 time steps, and three runs per version. Parallel versions used 8 threads. All versions produced a center temperature of 20.51 degrees and the same grid checksum, 20000080. They describe the earlier CPU experiment, not the RTX 3050 laptop.

| Version | Average runtime | Speedup over sequential |
|---|---:|---:|
| Sequential | 95.42 ms | 1.00× |
| OpenMP | 78.16 ms | 1.22× |
| Persistent C++ threads | 63.40 ms | 1.50× |
| Flat-array OpenMP | 65.04 ms | 1.47× |

The persistent C++ threads version was fastest in this Release comparison. Reusing workers across steps improved its result compared with the earlier implementation, which created and joined workers at every step. The flat-array OpenMP version was close behind. Runtime varies by computer and system load, so use the measurements in `release_benchmarks.csv` as the source for the included charts.

The same benchmark run recorded the following averages for all tested sizes:

| Grid size | Sequential | OpenMP (8) | Persistent C++ threads (8) | Flat-array OpenMP (8) |
|---|---:|---:|---:|---:|
| 500 × 500 | 20.14 ms | 20.61 ms | 23.31 ms | 22.66 ms |
| 1000 × 1000 | 95.42 ms | 78.16 ms | 63.40 ms | 65.04 ms |
| 1500 × 1500 | 246.94 ms | 128.92 ms | 101.64 ms | 83.16 ms |

At 500 × 500, the sequential version was fastest, as thread overhead is significant for a smaller workload. At 1000 × 1000, persistent C++ threads were fastest. At 1500 × 1500, the flat-array OpenMP version was fastest. All sizes produced matching checksums across the four solvers: 5000080, 20000080, and 45000080, respectively.

## Historical thread scaling — Intel Arc laptop

The proposal also called for benchmarks across thread counts. In this preserved experiment on the earlier Intel Arc 130V laptop, each version was run with 1, 2, 4 and 8 threads on all three grid sizes, with 10 runs per configuration, the laptop plugged in and Windows set to **Best performance**. Speedup is relative to the sequential time measured in the same sweep.

![Speedup vs. thread count](../thread_scaling.png)

| Grid | Version | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---:|---:|---:|---:|
| 500 × 500 | OpenMP | 0.95× | 1.24× | 1.36× | 1.34× |
| 500 × 500 | C++ threads | 1.00× | 1.71× | 1.98× | 1.17× |
| 500 × 500 | Flat-array OpenMP | 1.02× | 1.27× | 1.42× | 0.94× |
| 1000 × 1000 | OpenMP | 0.82× | 1.78× | 2.35× | 2.73× |
| 1000 × 1000 | C++ threads | 0.95× | 2.02× | 2.21× | 2.52× |
| 1000 × 1000 | Flat-array OpenMP | 1.01× | 2.01× | 2.91× | 2.94× |
| 1500 × 1500 | OpenMP | 1.01× | 1.67× | 2.62× | 2.65× |
| 1500 × 1500 | C++ threads | 1.07× | 1.74× | 2.25× | 2.45× |
| 1500 × 1500 | Flat-array OpenMP | 1.00× | 1.78× | 2.55× | 2.72× |

Observations:

- With one thread, every version runs at about sequential speed, so the parallel code adds little overhead of its own.
- Going from 1 to 2 threads gives close to the ideal 2× on the 1000 and 1500 grids.
- Above 4 threads, speedup flattens at about 2.5–2.9×. The stencil does about 4 floating-point operations per 16 bytes moved, so all threads compete for the same memory bandwidth, and adding threads adds little once that bandwidth is used up.
- On the 500 × 500 grid, 8 threads are slower than 4. Each step is only about 13 ms ÷ 100 = 0.13 ms of work, so the cost of synchronizing 8 threads every step outweighs the extra parallelism.

These runs used a higher power setting and more repetitions than the 8-thread comparison above, so their absolute times are lower and the two sets of numbers should not be mixed. The raw results are in `benchmarks_1threads.csv`, `benchmarks_2threads.csv`, `benchmarks_4threads.csv` and `benchmarks_8threads.csv`. To reproduce them:

```powershell
foreach ($t in 1,2,4,8) {
    powershell -ExecutionPolicy Bypass -File .\run_benchmarks.ps1 -Threads $t -Runs 10
    Copy-Item release_benchmarks.csv "benchmarks_${t}threads.csv"
}
python thread_sweep_plot.py
```

(The loop overwrites `release_benchmarks.csv`; copy it first if you want to keep the earlier results.)
