# eiselems/llama.cpp: how this fork works

This fork is kept for good. It follows upstream ggml-org/llama.cpp completely and carries our performance work
(local MoE models on an RTX 3070 8 GB + 32 GB RAM) as a small stack of commits on top.

## Branches and tags

| Ref | What it is | Rules |
|---|---|---|
| `master` | 1:1 mirror of upstream `master` | Never commit to it. Only fast-forward to `origin/master`. |
| `perf` | `master` + our commits (patch stack) | Every commit is one measured improvement. Updated by **rebase** onto `master`, never by merging upstream in. |
| `perf-YYYY-MM-DD` (tags) | `perf` before each rebase | Launchers and old measurements point at these; nothing is ever lost. |
| `try/<name>` | Experiments | Kept when rejected, with the measurement in the last commit message. Not merged into `perf`. |
| `archive/*` (tags) | Finished older lines of work | `archive/inkling-250k`: the Inkling 2 fork (Inkling launchers still run from it). `archive/qwen4-20261204`: the same + Qwen4 support. |

Remotes: `origin` = ggml-org/llama.cpp (fetch only: its push URL is set to `no_push_to_upstream`), `fork` = eiselems/llama.cpp.

```sh
git remote set-url --push origin no_push_to_upstream   # once per clone
git config rerere.enabled true                         # once per clone: reuse conflict resolutions
```

## Sync `master` with upstream

```sh
git fetch origin
git push fork origin/master:master        # fast-forward only; refuses if master ever diverged
```

## Bring `perf` up to date (rebase), about weekly

Small, frequent rebases conflict far less than rare big ones.

```sh
git fetch origin && git push fork origin/master:master
git tag -a perf-$(date +%F) perf -m "perf before rebase onto $(git rev-parse --short origin/master)"
git push fork perf-$(date +%F)
git switch perf && git rebase origin/master   # resolve conflicts commit by commit (rerere remembers them)
# build + checks (below), then:
git push --force-with-lease fork perf
```

While resolving a conflict:
- Upstream's code and API win. Our commit adapts to it.
- If upstream now has its own version of one of our changes, **drop our commit** (`git rebase --skip`) and note it in
  the "Dropped" list below. Re-measure: if ours was faster, re-add the difference as a new commit on top of upstream's.
- Never resolve a conflict by bringing back an older upstream version of a file.

## Rules for commits on `perf`

- **Additive.** New files, small hooks, opt-in flags or env variables (`LLAMA_*`, `GGML_CUDA_*`). Do not rewrite
  upstream functions in place where a hook does the job: in-place rewrites are what makes rebases expensive.
- **One improvement per commit**, self-contained, builds on its own.
- **Measured.** The commit message states the gain and how it was measured (model, context, depth, t/s before/after),
  and whether the output is exact (greedy identical) or approximate.
- **Generic over model-specific.** Model-specific code (one architecture's graph or kernels) only when it pays off
  clearly, in its own commits.
- Default off when a change can hurt other models or setups; launchers turn it on.
- Commit messages: `area : what it does (FLAG=...)`, then the numbers. End with the agent's
  `Co-Authored-By:` line if an agent wrote it. No upstream issue/PR references we did not take part in.

## Checks after every rebase or new commit

1. Build (CUDA, sm_86):
   ```sh
   cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
         -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++ -DGGML_NATIVE=ON
   cmake --build build -j 10 --target llama-server test-backend-ops
   ```
2. `build/bin/test-backend-ops -b CUDA0 -o <ops the change touches>` (e.g. `FLASH_ATTN_EXT`, `MUL_MAT_ID`).
3. Greedy output (temperature 0) identical to the previous `perf` build for the models in use.
4. Speed: decode + prefill at several depths against the previous `perf` build, same settings, same session.

### Benchmark guards (mandatory)

An unguarded benchmark queue froze the machine once (VRAM then RAM exhausted). Every benchmark server runs in
`systemd-run --user --scope -p MemoryMax=26G -p MemorySwapMax=0`, starts only when no other llama-server runs,
MemAvailable >= 24 GB and VRAM is back at the desktop level, and runs next to a kernel-log watchdog (NVKMS,
page allocation failure, oom-kill, Xid) that kills the server. One server at a time.

## Upstream policy

No pushes, PRs, issues, comments or PR texts to ggml-org/llama.cpp from this fork, by people or agents (decided
2026-11-24). Upstream's `AGENTS.md` contribution rules apply to ggml-org only; forks are exempt.

## Current work (2026-12)

Qwen4-35B-A3B (arch `qwen4exp`) on upstream + measured ports from `archive/inkling-250k`, in this order:
1. MoE cache extras: auto size (`--moe-cache-mib auto`, `--moe-cache-margin-mib`), async fill, prefetch skip, dedup
2. Expert prefetch / staging slots (`LLAMA_EXPERT_PREFETCH*`), padding fix
3. Fewer host syncs in MoE decode, q8_1 input reuse, host buffers on huge pages
4. q4_0 single-token decode attention (`GGML_CUDA_FATTN_DEC_Q4*`, pipelined, no f16 scratch)
5. Lazy KV (`LLAMA_KV_LAZY`) for Qwen4's hybrid cache (`llama-memory-hybrid-idx`)
6. Qwen4: sparse QSA decode (gather the top-2048 cells instead of a dense mask), smaller compute buffer at long context

Inkling-only work (attention bias kernels K1/K3/K10, Inkling 2 graph/fusion, SiTU) stays in `archive/inkling-250k`
until it is ported as its own commits.

## Dropped (upstream has it)

| Our change | Upstream |
|---|---|
| compact attention bias (early PR version) | #32740, #33063, #33178 |
| Inkling 2 glue-chain fusion (early PR version) | #33060, #33504, #33507 |
