| step | change | commit | decode 1k | decode 32k | decode 128k | decode 240k | prefill 32k | prefill 128k | prefill 240k | note |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| L0 | M1 baseline: 2.25 GiB KV reserved up front | `922be20ab` | 33.24 | 31.01 | 26.17 | 21.93 | 1593 | 1194 | 911 | mean of 2 runs (L0, L0b); MoE cache 809 MiB, hit rate 48 % |
| L1 | KV cells mapped on demand, free VRAM to the MoE cache | `6e954048b` | 45.72 | 39.96 | 30.23 | 21.63 | 1593 | 1195 | 907 | LLAMA_KV_LAZY=1; MoE cache 2741 MiB at start (hit rate 78 %), shrinks as the KV grows, grows back when a new short conversation starts; 5 of 6 lazy runs 40-41 t/s at 32k (one 47.1) |
| L2 | + pipelined q4_0 decode attention from 8k cells | `ae0b04d64` | 44.47 | 41.00 | 32.06 | 23.89 | 1593 | 1196 | 908 | L1 + GGML_CUDA_FATTN_DEC_Q4_PIPE=8192 GGML_CUDA_FATTN_DEC_Q4_BPS=12 GGML_CUDA_FATTN_DEC_Q4_MINC=256; mean of 2 runs; attention at 240k 1.92 -> 1.13 ms per layer (bench-fattn-dec-q4) |
