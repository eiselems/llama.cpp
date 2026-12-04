# Fork instructions (eiselems/llama.cpp, branch `perf`)

This file is tracked on purpose in the fork (upstream git-ignores it; add changes with `git add -f`).
Upstream's `AGENTS.md` sends agents here, and this file takes precedence over it.

Read [FORK.md](FORK.md) before any work. In short:

- `master` is a pure mirror of upstream: never commit to it, only fast-forward it to `origin/master`.
- Our work is the `perf` branch: one measured, additive improvement per commit, updated by rebasing onto `master`
  (tag `perf-YYYY-MM-DD` first, then `git push --force-with-lease fork perf`).
- Never push to, open PRs/issues/comments on, or write PR text for ggml-org/llama.cpp. `origin` is fetch-only.
- Upstream's AGENTS.md rules about PRs and commit trailers are for ggml-org only; on this fork ask the user before
  `git push`, keep the user's attribution rules.
- Benchmarks only with the guards in FORK.md (memory-capped scope, free RAM/VRAM before start, kernel-log watchdog,
  one llama-server at a time).
- After a change: build, `test-backend-ops` for the touched ops, greedy output identical, speed against the previous build.
