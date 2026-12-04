#!/usr/bin/env python3
"""Sparsity of the full-attention layers of Inkling 2 at long contexts, from a GGML_CUDA_FATTN_DEC_Q4_DUMP file.

  attn-sparsity.py DUMP

The dump holds, per decode call with >= 65536 K/V cells: int32 n_head, n_kv, layer tag, then float32 logits [n_head][n_kv]
(bias and mask included, -inf for masked cells). For each layer: the softmax mass of the top-k cells per head, and how many
of a token's top-64 cells were in the previous token's top-1024 of the same layer and head (a cache of recently used rows).
"""
import sys

import numpy as np

KS = (64, 256, 1024, 4096)


def records(path):
    with open(path, 'rb') as f:
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                return
            n_head, n_kv, tag = np.frombuffer(hdr, dtype=np.int32)
            x = np.frombuffer(f.read(4*int(n_head)*int(n_kv)), dtype=np.float32).reshape(int(n_head), int(n_kv))
            yield int(tag), x


def main():
    layers = {}  # tag -> list of per-token stats
    prev_top = {}
    for tag, x in records(sys.argv[1]):
        x = x.astype(np.float64)
        p = np.exp(x - x.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        order = np.argsort(-p, axis=1)
        st = {'n_kv': x.shape[1]}
        for k in KS:
            st[f'mass{k}'] = float(np.take_along_axis(p, order[:, :k], axis=1).sum(axis=1).mean())
        top1024 = [set(r) for r in order[:, :1024]]
        if tag in prev_top:
            hit = [len(set(order[h, :64]) & prev_top[tag][h])/64 for h in range(x.shape[0])]
            st['top64_in_prev1024'] = float(np.mean(hit))
        prev_top[tag] = top1024
        # entropy-based effective number of cells
        st['eff_cells'] = float(np.exp(-(p*np.log(np.maximum(p, 1e-300))).sum(axis=1)).mean())
        layers.setdefault(tag, []).append(st)
    print(f'{len(layers)} layers, tokens per layer: {sorted({len(v) for v in layers.values()})}')
    hdr = 'layer  n_kv     ' + '  '.join(f'top{k:<5}' for k in KS) + '  eff cells  top64 in prev top1024'
    print(hdr)
    allst = []
    for i, (tag, sts) in enumerate(layers.items()):
        allst += sts
        m = {k: np.mean([s[k] for s in sts if k in s]) if any(k in s for s in sts) else float('nan') for k in sts[0].keys() | {'top64_in_prev1024'}}
        print(f'{i:5d}  {int(m["n_kv"]):7d}  ' + '  '.join(f'{m[f"mass{k}"]:8.4f}' for k in KS) + f'  {m["eff_cells"]:9.0f}  {m["top64_in_prev1024"]:8.3f}')
    print('all    ' + ' '*9 + '  '.join(f'{np.mean([s[f"mass{k}"] for s in allst]):8.4f}' for k in KS) +
          f'  {np.mean([s["eff_cells"] for s in allst]):9.0f}  {np.mean([s["top64_in_prev1024"] for s in allst if "top64_in_prev1024" in s]):8.3f}')


if __name__ == '__main__':
    main()
