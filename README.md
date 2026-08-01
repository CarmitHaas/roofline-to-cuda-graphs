# Roofline to CUDA Graphs — GPU performance, measured on one H100

Three connected assignments that walk from the roofline model down to CUDA graph capture, with every graded number coming from a single ~43-minute H100 session (~$3, instance torn down the same evening). The through-line: on a modern GPU the bottleneck is rarely the math — it's memory traffic first, then kernel-launch overhead.

![PyTorch](https://img.shields.io/badge/pytorch-2.12-EE4C2C) ![CUDA](https://img.shields.io/badge/CUDA-12.6%20wheels-76B900) ![GPU](https://img.shields.io/badge/GPU-H100%20SXM-black)

## What I built

- **HW1 — Roofline** ([notebook](hw1_roofline_carmit_shemesh_haas.ipynb)): timed microbenchmarks (elementwise op, matmul N-sweep, a synthetic compute-K kernel eager vs `torch.compile`) placed on an H100 SXM roofline: 989 bf16 TFLOP/s peak, 3.35 TB/s bandwidth, ridge ≈ 295 FLOP/byte.
- **HW2 — Decode-loop optimization** ([notebook](hw2_decode_optimization_carmit_shemesh_haas.ipynb)): profiled a greedy decode loop, then removed the two real costs — recomputing the whole prefix every step (KV cache via the transformers 5.x `Cache` object) and per-step host syncs (no `.item()` in the loop) — verified with the PyTorch profiler.
- **HW3 — Launch overhead and CUDA graphs** ([notebook](hw3_compile_cuda_graphs_carmit_shemesh_haas.ipynb)): measured per-launch overhead directly, then attacked it three ways — `torch.compile` default, `torch.compile` with the decode step fixed to compile into one graph, and a hand-captured CUDA graph replayed per step.

## Results — honest

**HW1.** The roofline behaves exactly as advertised, and the interesting result is the fusion gap: eager compute-K stays flat at ~0.67 TFLOP/s no matter how much compute per byte you add, because every op round-trips through memory. Compiled, the same kernel climbs to 48 TFLOP/s at K=64.

![Roofline](results/hw1/roofline.png)

| Benchmark | Measured | vs peak |
|---|---|---|
| elementwise (AI=0.25) | 2607 GB/s | 78% of 3.35 TB/s — memory-bound, as the model predicts |
| matmul N=4096 (bf16) | 804 TFLOP/s | 81% of 989 TFLOP/s — compute-bound |
| compute-K eager, any K | ~0.67 TFLOP/s | flat — memory round-trips dominate |
| compute-K compiled, K=64 | 48 TFLOP/s | fusion removes the round-trips |

**HW2.** Total speedup **2.99x** (greedy decode, batch 1, 128 new tokens). The honest surprise: the KV cache — which removes ~85x of *wasted compute* — bought only **1.27x**, because the loop was launch-bound, not compute-bound. The rest came from `torch.compile`. And bf16 was a *loss* at this batch-1 tiny-model shape; I kept it out of the final config. The before/after profiler traces are in [results/hw2/](results/hw2/) (gzipped — open them in [Perfetto](https://ui.perfetto.dev/) or `chrome://tracing`).

<img src="assets/hw2_speedup_ladder.png" width="640" alt="HW2 speedup ladder: baseline 1.00x, +KV cache 1.27x, +torch.compile 2.99x">


**HW3.** Per-launch overhead measured at **6.31 us** — visible as the flat floor below: tiny elementwise ops cost the same regardless of size until the data gets big enough for bandwidth to take over.

![Launch overhead](results/hw3/launch_overhead.png)

With dozens of kernel launches per decode step, launches alone explain most of the eager step time — which is why replaying the whole step as one CUDA graph wins:

![HW3 step latency](charts/hw3_step_latency.png)

- `torch.compile` default is **slower than eager** (0.88x) — graph breaks in the unfixed step mean compile overhead without fusion wins.
- `torch.compile` mode `reduce-overhead` **fails by design** here (accessing overwritten CUDA-graph outputs) — that error is the assignment's Q3 material, not a bug.
- The manual CUDA graph hits **3.56x** (194.0 → 54.4 us/step).

## What bit me

- **`pip install torch==2.12.1` pulls `+cu130` wheels**, which the Nebius `ubuntu22.04-cuda12` image (driver 550 = CUDA 12.4) cannot run. Fix: install from the `whl/cu126` index — runs via minor-version compatibility.
- **Probe `torch.compile` before the metered run.** A one-liner compile test (plus `build-essential`, a working `triton` import, and a writable `TORCHINDUCTOR_CACHE_DIR`) is the difference between a graded result and the "compiled beats eager" lesson silently vanishing mid-session:

  <img src="assets/probe_card.png" width="640" alt="The 10-second probe: assert cuda available, print device name, compile a lambda — on a fresh H100 the first assert can fail with no error, just wrong wheels">

- An earlier exercise lost points on an L40 — graded numbers come from the GPU the spec assumes. H100 or don't bother.

## Reproduce it

1. Provision an H100 (these ran on Nebius, `gpu-h100-sxm`), install `torch==2.12.1` **from the cu126 wheel index** and `transformers==5.12.1`.
2. Probe compile: `python -c "import torch; f = torch.compile(lambda x: x*2+1); print(f(torch.randn(8, device='cuda')))"`
3. Execute each notebook in place: `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 <notebook>`. Each writes its artifacts into `results/`.

## Repo layout

| Path | What it is |
|---|---|
| `hw1_roofline_*.ipynb` | Roofline model + microbenchmarks, executed with outputs |
| `hw2_decode_optimization_*.ipynb` | Decode-loop profiling and optimization, executed with outputs |
| `hw3_compile_cuda_graphs_*.ipynb` | Launch overhead, torch.compile modes, manual CUDA graph |
| [results/](results/) | Notebook-written artifacts: roofline plot + data, HW3 latency plots |
| [charts/make_hw3_chart.py](charts/make_hw3_chart.py) | Regenerates the README summary chart from the HW3 output numbers |
