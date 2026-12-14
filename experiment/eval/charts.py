"""Small inline-SVG charts for the report (no JS, no CDN). Colours come from CSS custom properties with light
fallbacks, so the same SVG works inside report.html (light / dark) and as a standalone file.

Palette: reference categorical slots 1-3 (blue, orange, aqua), validated adjacent-pair CVD / normal-vision in both modes;
aqua is below 3:1 on the light surface -> every series is direct-labelled and every chart has a table next to it.
Hover: native <title> tooltip on every marker / bar (hit area larger than the mark).
"""
import html
import math

S = [("--s1", "#2a78d6"), ("--s2", "#eb6834"), ("--s3", "#1baf7a")]
FG, MUTED, LINE, SURF = "var(--fg, #1d2321)", "var(--muted, #68716d)", "var(--line, #dfe3e0)", "var(--card, #ffffff)"
FONT = 'font-family="Pretendard, -apple-system, \'Apple SD Gothic Neo\', \'Noto Sans KR\', sans-serif"'


def col(i):
    v, d = S[i]
    return f"var({v}, {d})"


def esc(s):
    return html.escape(str(s))


def _open(w, h, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" role="img" '
            f'aria-label="{esc(title)}" {FONT}>', f'<rect width="{w}" height="{h}" fill="{SURF}"/>']


def _legend(names, x, y):
    out, cx = [], x
    for i, n in enumerate(names):
        out.append(f'<line x1="{cx}" y1="{y}" x2="{cx + 16}" y2="{y}" stroke="{col(i)}" stroke-width="3" stroke-linecap="round"/>')
        out.append(f'<text x="{cx + 22}" y="{y + 4}" font-size="12" fill="{FG}">{esc(n)}</text>')
        cx += 30 + 7.2 * len(n) + 10
    return out


def line_panel(x0, y0, w, h, title, xs, xlabels, series, xlog=False, band=None, ylabel=True, end_labels=True):
    """one panel: series = [(name, ys)] with ys in 0..1 (None = no value). Returns svg parts."""
    out = []
    pl, pr, pt, pb = 40, (150 if end_labels else 14), 26, 34
    X0, X1, Y0, Y1 = x0 + pl, x0 + w - pr, y0 + pt, y0 + h - pb
    fx = (lambda v: math.log(v)) if xlog else (lambda v: v)
    lo, hi = fx(min(xs)), fx(max(xs))
    px = lambda v: X0 + (fx(v) - lo) / (hi - lo) * (X1 - X0)
    py = lambda v: Y1 - v * (Y1 - Y0)
    out.append(f'<text x="{x0 + 4}" y="{y0 + 14}" font-size="13" font-weight="600" fill="{FG}">{esc(title)}</text>')
    if band:
        a, b, lab = band
        out.append(f'<rect x="{px(a):.1f}" y="{Y0}" width="{px(b) - px(a):.1f}" height="{Y1 - Y0}" fill="var(--line, #dfe3e0)" opacity="0.45"/>')
        out.append(f'<text x="{(px(a) + px(b)) / 2:.1f}" y="{Y0 + 12}" font-size="10.5" text-anchor="middle" fill="{MUTED}">{esc(lab)}</text>')
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{X0}" y1="{py(t):.1f}" x2="{X1}" y2="{py(t):.1f}" stroke="{LINE}" stroke-width="1"/>')
        if ylabel:
            out.append(f'<text x="{X0 - 6}" y="{py(t) + 4:.1f}" font-size="10.5" text-anchor="end" fill="{MUTED}">{int(t * 100)}%</text>')
    for v, lab in zip(xs, xlabels):
        out.append(f'<text x="{px(v):.1f}" y="{Y1 + 16}" font-size="10.5" text-anchor="middle" fill="{MUTED}">{esc(lab)}</text>')
    ends = []
    for i, (name, ys) in reversed(list(enumerate(series))):      # series 1 drawn last = on top
        pts = [(px(x), py(y), x, y) for x, y in zip(xs, ys) if y is not None and not (isinstance(y, float) and math.isnan(y))]
        if not pts:
            continue
        d = " ".join(f"{'M' if k == 0 else 'L'}{a:.1f},{b:.1f}" for k, (a, b, _, _) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{col(i)}" stroke-width="2" stroke-linejoin="round"/>')
        for a, b, xv, yv in pts:
            tip = f"{name} · {xlabels[xs.index(xv)]}: {yv * 100:.0f}%"
            out.append(f'<g><title>{esc(tip)}</title><circle cx="{a:.1f}" cy="{b:.1f}" r="9" fill="transparent"/>'
                       f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{col(i)}" stroke="{SURF}" stroke-width="2"/></g>')
        ends.append([pts[-1][1], pts[-1][0], name, i])
    if end_labels and ends:                          # direct labels at the line ends, pushed apart
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 13)
        for yv, xv, name, i in ends:
            out.append(f'<text x="{xv + 8:.1f}" y="{yv + 4:.1f}" font-size="11" fill="{FG}">'
                       f'<tspan fill="{col(i)}">●</tspan> {esc(name)}</text>')
    return out


def line_chart(title, panels, names, w=1000, cols=2, ph=250, xlog=False, band=None, end_labels=True):
    """panels = [(panel_title, xs, xlabels, [ys per series])] -> svg string (small multiples, shared y 0..100%)."""
    rows = math.ceil(len(panels) / cols)
    pw = w / cols
    h = 44 + rows * ph
    out = _open(w, h, title)
    out += _legend(names, 8, 18)
    for n, (pt, xs, xl, yss) in enumerate(panels):
        r, c = divmod(n, cols)
        out += line_panel(c * pw, 34 + r * ph, pw, ph, pt, xs, xl, list(zip(names, yss)), xlog=xlog,
                          band=band, end_labels=end_labels)
    out.append("</svg>")
    return "\n".join(out)


def grouped_bars(title, groups, names, values, w=760, h=300, fmt=lambda v: f"{v:.2f}"):
    """values[s][g] in 0..1. Bars <= 22px, 4px rounded top, 2px gap, value label on each bar."""
    out = _open(w, h, title)
    out += _legend(names, 8, 18)
    X0, X1, Y0, Y1 = 46, w - 14, 46, h - 36
    py = lambda v: Y1 - v * (Y1 - Y0)
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{X0}" y1="{py(t):.1f}" x2="{X1}" y2="{py(t):.1f}" stroke="{LINE}"/>')
        out.append(f'<text x="{X0 - 6}" y="{py(t) + 4:.1f}" font-size="10.5" text-anchor="end" fill="{MUTED}">{t:.2f}</text>')
    gw = (X1 - X0) / len(groups)
    bw = min(22, (gw - 30) / len(names) - 2)
    for g, gl in enumerate(groups):
        cx = X0 + gw * (g + 0.5)
        start = cx - (len(names) * (bw + 2) - 2) / 2
        for s, nm in enumerate(names):
            v = values[s][g]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            x = start + s * (bw + 2)
            top, r = py(v), min(4, max(0.0, (Y1 - py(v)) / 2))
            path = (f"M{x:.1f},{Y1} L{x:.1f},{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} "
                    f"L{x + bw - r:.1f},{top:.1f} Q{x + bw:.1f},{top:.1f} {x + bw:.1f},{top + r:.1f} L{x + bw:.1f},{Y1} Z")
            out.append(f'<g><title>{esc(f"{nm} · {gl}: {fmt(v)}")}</title><rect x="{x - 3:.1f}" y="{Y0}" width="{bw + 6:.1f}" '
                       f'height="{Y1 - Y0}" fill="transparent"/><path d="{path}" fill="{col(s)}"/></g>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{top - 5:.1f}" font-size="10.5" text-anchor="middle" fill="{FG}">{fmt(v)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{Y1 + 18}" font-size="12" text-anchor="middle" fill="{FG}">{esc(gl)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def hbar_multiples(title, panels, labels, w=1000, cols=2, highlight=0):
    """panels = [(panel_title, values 0..1, value_fmt)]; one series (the method) per row, the reference row darker."""
    rows = math.ceil(len(panels) / cols)
    rh, ph = 22, 40 + 22 * len(labels)
    h = 10 + rows * ph
    pw = w / cols
    out = _open(w, h, title)
    lw = 150
    for n, (pt, vals, f) in enumerate(panels):
        r, c = divmod(n, cols)
        x0, y0 = c * pw, 10 + r * ph
        X0, X1 = x0 + lw, x0 + pw - 56
        out.append(f'<text x="{x0 + 4}" y="{y0 + 14}" font-size="13" font-weight="600" fill="{FG}">{esc(pt)}</text>')
        for k, (lab, v) in enumerate(zip(labels, vals)):
            y = y0 + 26 + k * rh
            out.append(f'<text x="{X0 - 8}" y="{y + 12}" font-size="11.5" text-anchor="end" fill="{FG}">{esc(lab)}</text>')
            out.append(f'<rect x="{X0}" y="{y + 3}" width="{X1 - X0}" height="12" rx="6" fill="{LINE}" opacity="0.5"/>')
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            bw = max(2.0, min(1.0, v) * (X1 - X0))
            fill = col(0) if k == highlight else "var(--s1soft, #86b6ef)"
            out.append(f'<g><title>{esc(f"{lab} · {pt}: {f(v)}")}</title><rect x="{X0}" y="{y + 3}" width="{bw:.1f}" height="12" rx="4" fill="{fill}"/></g>')
            out.append(f'<text x="{X0 + bw + 6:.1f}" y="{y + 13}" font-size="11" fill="{FG}">{f(v)}</text>')
    out.append("</svg>")
    return "\n".join(out)
