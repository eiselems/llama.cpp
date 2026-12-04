#!/usr/bin/env python3
# Renders docs/inkling-perf/progress-250k.svg (+ progress-250k-table.md) from docs/inkling-perf/progress-250k.tsv (stdlib only).
#
# The 250k chart: steps that only show with a long context (KV cache, long-context attention) are measured on the
# 250k launcher (-c 256000) with one prompt per length (1k, 32k, 128k, 240k), greedy, 600 tokens decoded after each:
# ~/eval-runs-20261122-inkling/kvprof/b250.sh. Each step is measured in the same session as a control (the previous step).
#
# progress-250k.tsv columns: step  commit  change  tg1k  tg32k  tg128k  tg240k  pp32k  pp128k  pp240k  note
import csv, html, os, sys, textwrap

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'inkling-perf')
rows = list(csv.DictReader(open(os.path.join(root, 'progress-250k.tsv')), delimiter='\t'))
if not rows:
    sys.exit('no rows')

W, PAD_L, PAD_R = 1040, 64, 130
PANEL_H, GAP, TOP = 220, 64, 96
X_LAB = 70
H = TOP + 30 + 2*PANEL_H + GAP + X_LAB
plot_w = W - PAD_L - PAD_R
n = len(rows)
xs = [PAD_L + (plot_w*(i + 0.5)/n) for i in range(n)]

# categorical slots 1-4 (same palette as progress.svg, extended), plus dash patterns so identity is not color alone
CSS = """
.bg { fill: #fcfcfb; }
text { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; fill: #52514e; font-size: 12px; }
.title { fill: #0b0b0b; font-size: 15px; font-weight: 600; }
.ptitle { fill: #0b0b0b; font-size: 13px; font-weight: 600; }
.tick { fill: #8a8984; font-size: 11px; }
.grid { stroke: #e6e5e0; stroke-width: 1; }
.base { stroke: #8a8984; stroke-width: 1; }
.val { fill: #0b0b0b; font-size: 11px; font-weight: 600; }
.l1, .l2, .l3, .l4 { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.l1 { stroke: #2a78d6; } .l2 { stroke: #eb6834; stroke-dasharray: 6 4; }
.l3 { stroke: #1f9e6e; stroke-dasharray: 2 3; } .l4 { stroke: #7a4fc9; stroke-dasharray: 10 3 2 3; }
.m1 { fill: #2a78d6; } .m2 { fill: #eb6834; } .m3 { fill: #1f9e6e; } .m4 { fill: #7a4fc9; }
.m1, .m2, .m3, .m4 { stroke: #fcfcfb; stroke-width: 2; }
@media (prefers-color-scheme: dark) {
  .bg { fill: #1a1a19; }
  text { fill: #c3c2b7; }
  .title, .ptitle, .val { fill: #f0efec; }
  .tick { fill: #8f8e88; }
  .grid { stroke: #33332f; }
  .base { stroke: #8f8e88; }
  .l1 { stroke: #3987e5; } .l2 { stroke: #d95926; } .l3 { stroke: #2bb383; } .l4 { stroke: #a585e3; }
  .m1 { fill: #3987e5; } .m2 { fill: #d95926; } .m3 { fill: #2bb383; } .m4 { fill: #a585e3; }
  .m1, .m2, .m3, .m4 { stroke: #1a1a19; }
}
"""


def nice_max(v):
    for mag in (1, 10, 100, 1000, 10000):
        for step in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5):
            if step*mag >= v*1.08:
                return step*mag
    return v*1.1


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
       f'aria-label="Inkling-2-Mini decode and prefill speed at 250k context per optimization step">',
       f'<style>{CSS}</style>', f'<rect class="bg" width="{W}" height="{H}"/>',
       f'<text class="title" x="{PAD_L}" y="26">Inkling-2-Mini on RTX 3070 8 GB - 250k context launcher (-c 256000), per step</text>',
       f'<text x="{PAD_L}" y="44">tokens/s, higher is better. One prompt per length, greedy, 600 tokens decoded after it; q4_0 KV, bartowski IQ4_XS, S41/M1 base.</text>']


# slots: the color/dash slot of each series, the same per prompt length in both panels
def panel(y0, title, keys, names, slots):
    vals = [f(r[k]) for r in rows for k in keys if f(r[k]) is not None]
    vmax = nice_max(max(vals))
    y = lambda v: y0 + PANEL_H - (v/vmax)*PANEL_H
    out.append(f'<text class="ptitle" x="{PAD_L}" y="{y0 - 10}">{title}</text>')
    for i in range(5):
        v = vmax*i/4
        out.append(f'<line class="{"base" if i == 0 else "grid"}" x1="{PAD_L}" x2="{PAD_L + plot_w}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        out.append(f'<text class="tick" x="{PAD_L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    last_labels = []
    for si, k, name in zip(slots, keys, names):
        pts = [(xs[i], y(f(r[k]))) for i, r in enumerate(rows) if f(r[k]) is not None]
        if len(pts) > 1:
            out.append(f'<polyline class="l{si}" points="' + ' '.join(f'{px:.1f},{py:.1f}' for px, py in pts) + '"/>')
        for i, r in enumerate(rows):
            v = f(r[k])
            if v is None:
                continue
            tip = html.escape(f"{r['step']} {r['change']} ({r['commit']}): {name} {v:g} t/s")
            out.append(f'<circle class="m{si}" cx="{xs[i]:.1f}" cy="{y(v):.1f}" r="5"><title>{tip}</title></circle>')
        if pts:
            last = [f(r[k]) for r in rows if f(r[k]) is not None][-1]
            last_labels.append([pts[-1][1], f'{name}: {last:g}', si])
    # direct labels right of the last points, pushed apart vertically
    last_labels.sort()
    for j in range(1, len(last_labels)):
        last_labels[j][0] = max(last_labels[j][0], last_labels[j - 1][0] + 14)
    for ly, text, si in last_labels:
        out.append(f'<text class="val" x="{xs[-1] + 12:.1f}" y="{ly + 4:.1f}">{html.escape(text)}</text>')


y_tg = TOP + 30
panel(y_tg, 'Decode after a prompt of', ['tg1k', 'tg32k', 'tg128k', 'tg240k'], ['1k', '32k', '128k', '240k'], [1, 2, 3, 4])
y_pp = y_tg + PANEL_H + GAP
panel(y_pp, 'Prefill of a prompt of', ['pp32k', 'pp128k', 'pp240k'], ['32k', '128k', '240k'], [2, 3, 4])

col_w = plot_w/n
chars = max(10, int(col_w/6.2))
for i, r in enumerate(rows):
    yb = y_pp + PANEL_H + 16
    out.append(f'<text class="ptitle" x="{xs[i]:.1f}" y="{yb}" text-anchor="middle" style="font-size:12px">{html.escape(r["step"])}</text>')
    for j, line in enumerate(textwrap.wrap(r['change'], chars)[:3]):
        out.append(f'<text class="tick" x="{xs[i]:.1f}" y="{yb + 14 + 13*j}" text-anchor="middle">{html.escape(line)}</text>')

lx, ly = PAD_L, 66
for si, name in enumerate(('1k prompt', '32k prompt', '128k prompt', '240k prompt'), start=1):
    out.append(f'<line class="l{si}" x1="{lx}" x2="{lx + 22}" y1="{ly}" y2="{ly}"/>')
    out.append(f'<circle class="m{si}" cx="{lx + 11}" cy="{ly}" r="4"/>')
    out.append(f'<text x="{lx + 28}" y="{ly + 4}">{name}</text>')
    lx += 28 + 7*len(name) + 24
out.append('</svg>')
open(os.path.join(root, 'progress-250k.svg'), 'w').write('\n'.join(out) + '\n')

md = ['| step | change | commit | decode 1k | decode 32k | decode 128k | decode 240k | prefill 32k | prefill 128k | prefill 240k | note |',
      '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
for r in rows:
    md.append(f"| {r['step']} | {r['change']} | `{r['commit']}` | {r['tg1k']} | {r['tg32k']} | {r['tg128k']} | {r['tg240k']} | "
              f"{r['pp32k']} | {r['pp128k']} | {r['pp240k']} | {r.get('note') or ''} |")
open(os.path.join(root, 'progress-250k-table.md'), 'w').write('\n'.join(md) + '\n')
print(f'{n} steps -> progress-250k.svg, progress-250k-table.md')
