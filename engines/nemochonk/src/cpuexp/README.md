# eng_cpuexp

Computes on the Xeon the experts that sit in RAM.

- `kernel` completes the int8 kernels of `eng_quant` with IQ2_XXS, IQ2_XS and MXFP4, for AVX2 and AVX-512.
- `CpuExperts` runs one ordered list of tasks on `par::Pool`: gate and up bands of every expert, then down bands, then the sums in job order. A task waits only for tasks claimed before it. Results have the same bits whatever the number of threads.

Measured by `cpuexp_bench quick` (30 December 2026, 4 threads, weights in RAM), in ms per expert:

| weights | 1 expert, 1 position | 6 experts, 1 position | 6 experts, 4 positions | goal, 1 position |
|---|---|---|---|---|
| Q1_0 | 0.27 | 0.25 | 0.35 | 0.24 (kernel alone) |
| IQ1_S | 0.61 | 0.57 | 0.96 | 0.70 |
| IQ1_S + IQ1_M | 0.58 | 0.56 | 0.91 | 0.71 |
| IQ2_XXS | 0.80 | 0.77 | 1.14 | 0.8 |
| IQ2_XS | 0.65 | 0.63 | 0.99 | 0.8 |
| MXFP4 | 0.84 | 0.65 | 1.20 | 0.6, missed |

Largest difference between SIMD and scalar kernels, relative to the norm of the terms: 5.3e-7.
Rounding the activations to int8 changes the output of a small synthetic expert by 2 % at most (relative norm); the effect on the real model has to be measured by the quality tests.
