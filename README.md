# gpubench

**GPU benchmarking with statistics you can trust, as a single Go binary.**
gpubench measures GPU kernels correctly (CUDA events, warm-up, many repetitions), summarises
them robustly (median, bootstrap confidence intervals, outlier detection), places them on
the roofline (% of peak bandwidth or FLOPS, memory- vs compute-bound), and **fails CI
when a kernel gets slower**, without failing it on noise.

```
gpubench info                                   # device, theoretical peaks, ridge point
gpubench run --out base.json --md               # built-in suites: memcpy, bandwidth, coalescing, compute, reduce
gpubench kernel examples/saxpy.json --md        # benchmark any .cu kernel from a JSON spec
gpubench compile kernels/*.cu --arch compute_80 # NVRTC compile check: no GPU required
gpubench compare base.json current.json         # exit 1 on a statistically significant regression
```

- **Zero third-party dependencies:** Go standard library + cgo.
- **No CUDA toolkit needed to build:** libcuda and libnvrtc are loaded at run time with `dlopen`.
- The same binary runs everywhere. Without a GPU, `compile`, `compare` and `report` still work,
  which is exactly what a CI runner needs.

## Why
Teams that ship GPU code (inference engines, data pipelines, simulation) all face the same
problem: performance regressions sneak in, and naive checks are useless. Comparing two
median timings fails builds on random noise, so people turn the check off. gpubench applies
the statistics that make an automatic gate trustworthy:

| A change is a **regression** only if it is... | because... |
|---|---|
| larger than a practical threshold (default 5%) | tiny changes aren't worth blocking a merge |
| statistically significant (Mann-Whitney U, p < 0.01) | it must not be noise |
| confidently positive (bootstrap 95% CI of the median ratio > 1) | the size of the effect must be clear too |

In a test with 100 pairs of runs from the *same* distribution, gpubench raised **at most 3
false alarms**, while still catching a real 12% slowdown every time.

## Architecture

```mermaid
flowchart LR
    CLI[cmd/gpubench<br/>main goroutine<br/>LockOSThread] --> CU[internal/cuda<br/>cgo + dlopen<br/>Driver API + NVRTC]
    CLI --> SU[internal/suites<br/>built-in kernels]
    CLI --> SP[internal/spec<br/>JSON kernel specs]
    SU --> CU
    SP --> CU
    CU -->|CUDA events| S[samples ms]
    S --> ST[internal/stats<br/>median, bootstrap CI,<br/>Tukey outliers, Mann-Whitney]
    ST --> R[internal/report<br/>roofline, JSON, Markdown]
    R --> CMP[internal/compare<br/>regression verdicts<br/>exit code]
```

## What's verified (without a GPU)
| Check | How |
|---|---|
| Quantiles, std, Mann-Whitney U (with ties) | equal to numpy / scipy to 1e-12 |
| Regression detector | catches 12% slowdowns and 20% speedups; ≤ 3/100 false alarms on identical distributions; never fails on < 5 samples |
| NVRTC binding | compiles the built-in suites for sm_75, sm_80 and sm_89, and returns the compiler log on errors |
| Driver binding | a clean `ErrNoDriver` when libcuda is absent |
| CLI | exit codes for usage (2), errors (3), regressions (1), `--no-fail`, `--threshold` |
| Roofline | T4 peaks computed as ~320 GB/s and ~8,141 GFLOPS from device attributes |

GPU runs (`info`, `run`, `kernel`) are exercised in `notebooks/colab_gpubench.ipynb` on a free T4.

## Built-in suites
| suite | measures | why it matters |
|---|---|---|
| `memcpy` | H2D/D2H pageable vs pinned, D2D | the PCIe ceiling and the value of pinned memory |
| `bandwidth` | grid-stride copy kernel | achievable DRAM bandwidth (vs theoretical) |
| `coalescing` | strided copies, stride 1…32 | how uncoalesced access destroys bandwidth |
| `compute` | 4 independent FMA chains/thread | achievable FP32 throughput |
| `reduce` | warp-shuffle sum | a realistic memory-bound reduction |

## Benchmark your own kernel
```json
{
  "name": "saxpy", "source": "saxpy.cu", "kernel": "saxpy",
  "grid": [1280, 1, 1], "block": [256, 1, 1],
  "args": [ {"f32": 2.0},
            {"buffer": "x", "bytes": 67108864, "init": "random"},
            {"buffer": "y", "bytes": 67108864, "init": "random"},
            {"i32": 16777216} ],
  "bytes_moved": 201326592, "flops": 33554432
}
```
Give `bytes_moved` and/or `flops`, and gpubench reports GB/s, GFLOPS, % of peak and whether
the kernel is memory- or compute-bound. Unknown fields, wrong argument shapes and blocks over
1024 threads are rejected with clear messages.

## In CI
```yaml
- run: gpubench run --out current.json
- run: gpubench compare baseline.json current.json   # fails the job on a real regression
```
Keep `baseline.json` from the main branch (as an artifact or committed). The Markdown output
can be posted as a PR comment.

## Build
```bash
make build      # CGO_ENABLED=1, needs gcc; no CUDA toolkit required
make test       # pip install nvidia-cuda-nvrtc-cu12 to also run the CUDA compile tests
```
Libraries are found automatically. Override with `GPUBENCH_LIBCUDA` / `GPUBENCH_NVRTC`.

## Lessons
1. [Calling CUDA from Go: cgo, dlopen and trampolines](docs/lessons/01-cgo-and-dlopen.md)
2. [Goroutines vs CUDA contexts](docs/lessons/02-goroutines-and-cuda-contexts.md)
3. [Regression detection in CI that doesn't cry wolf](docs/lessons/03-regressions-in-ci.md)
4. [Timing GPUs correctly](docs/lessons/04-timing-gpus.md)
5. [Peaks, ridge points and the roofline](docs/lessons/05-roofline.md)

More: [`docs/RESOURCES.md`](docs/RESOURCES.md) · [`ARTICLES.md`](ARTICLES.md)

## Talking about this project in an interview
- **Go + cgo:** dlopen'd libraries, C trampolines for function pointers, the cgo pointer rules
  (kernel arguments live in C memory), and resources that the garbage collector doesn't own
  (explicit `Free` with `defer`).
- **Concurrency:** CUDA contexts are per OS thread, so the CUDA goroutine is pinned with
  `runtime.LockOSThread`, and every call re-binds the context.
- **Statistics:** why medians, why non-parametric tests for skewed timings, why a threshold
  plus significance plus a CI, and how I measured the false-alarm rate.
- **Product thinking:** a tool that's useful on a CPU-only CI runner (compile checks,
  comparisons) and on a GPU box (measurements), with exit codes designed for pipelines.
- **Limits:** single device, default stream only, no Nsight integration (it complements
  Nsight Compute rather than replacing it).

## License
MIT
