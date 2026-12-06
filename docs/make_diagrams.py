"""Draw the README flowcharts as standalone SVG files.

    python docs/make_diagrams.py        # writes docs/*.svg
"""
import math
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
OUT.mkdir(parents=True, exist_ok=True)

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, INK2, BORDER, FILL = "#191919", "#5a5a5a", "#c6c6c6", "#f6f6f6"
BLUE_FILL, BLUE_EDGE, BLUE = "#eef5fe", "#6aabf1", "#257de0"
FRAME = "#9dc8f7"
STATUS = {"consistent": ("#e7f6ea", "#0aac23"), "uncertain": ("#fff6de", "#e0a000"),
          "suspicious": ("#fdeaea", "#dc3c3d")}


def rich(text: str, size: float) -> str:
    """Escape text; turn _{..} into subscripts and ^{..} into superscripts."""
    out, pos = [], 0
    shift = round(size * 0.28, 2)
    for m in re.finditer(r"([_^])\{([^}]*)\}", text):
        out.append(escape(text[pos:m.start()]))
        d = shift if m.group(1) == "_" else -shift * 1.3
        out.append(f'<tspan dy="{d}" font-size="{size * 0.74:.1f}">{escape(m.group(2))}</tspan>'
                   f'<tspan dy="{-d}">​</tspan>')
        pos = m.end()
    out.append(escape(text[pos:]))
    return "".join(out)


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def add(self, s):
        self.items.append(s)

    def text(self, x, y, s, size=12.5, color=INK, weight="normal", anchor="middle", style=""):
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                 f'text-anchor="{anchor}" {style}>{rich(s, size)}</text>')

    def box(self, x, y, w, h, title=None, lines=(), fill=FILL, edge=BORDER, tsize=14, lsize=12.5,
            line_colors=None, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
                 f'stroke="{edge}" stroke-width="1.3"{d}/>')
        rows = ([(title, tsize, "bold", INK)] if title else []) + [
            (l, lsize, "normal", (line_colors or {}).get(k, INK2)) for k, l in enumerate(lines)]
        heights = [s * 1.45 for _, s, _, _ in rows]
        yy = y + (h - sum(heights)) / 2
        for (s, size, weight, color), hh in zip(rows, heights):
            self.text(x + w / 2, yy + hh * 0.72, s, size, color, weight)
            yy += hh

    def arrow(self, *pts, color="#8a8a8a"):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6" '
                 f'marker-end="url(#arr)"/>')

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">\n'
                '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#8a8a8a"/>'
                '</marker></defs>\n'
                f'<rect width="{self.w}" height="{self.h}" rx="12" fill="#ffffff"/>\n')
        (OUT / name).write_text(head + "\n".join(self.items) + "\n</svg>\n")


def down(s, x, y1, y2):
    s.arrow((x, y1), (x, y2 - 1))


# ------------------------------------------------------------------------------ 1. overview
s = Svg(760, 1010)
X, W, CX = 70, 620, 380
y = 22
s.box(X, y, W, 58, "Annotated reasoning traces",
      ["4,935 DeepSeek-R1 traces · 190,126 spans · 7 labels"])
y1 = y + 58; y = y1 + 26; down(s, CX, y1, y)
s.box(X, y, W, 74, "1 · Prepare",
      ["remove the [label] tags; split the traces into 2 folds",
       "draw 1,000 spans per label per fold for fitting"])
y1 = y + 74; y = y1 + 26; down(s, CX, y1, y)
s.box(X, y, W, 74, "2 · Extract span vectors",
      ["one forward pass per trace with output_hidden_states=True",
       "keep the hidden state at each span's last token, at every layer"])
y1 = y + 74; y = y1 + 26; down(s, CX, y1, y)
s.box(X, y, W, 74, "3–4 · Center and choose the layer",
      ["subtract the balanced mean; per layer, mean intra-label cos − mean inter-label cos",
       "keep the best candidate layer l*"])
y1 = y + 74
# cross-fitting frame
fy = y1 + 26
fh = 44 + 92 + 40 + 92 + 44
s.box(X - 20, fy, W + 40, fh, fill="#fbfdff", edge=FRAME, dash="6 5")
s.text(X - 6, fy + fh - 15, "7 · Cross-fitting: fit on one fold's sample, score every span of the other fold",
       12.5, INK2, anchor="start")
by = fy + 44
bw = 290
xl, xr = X, X + W - bw
s.arrow((CX, y1), (CX, by - 14), (xl + bw / 2, by - 14), (xl + bw / 2, by - 1))
s.arrow((CX, by - 14), (xr + bw / 2, by - 14), (xr + bw / 2, by - 1))
s.box(xl, by, bw, 92, "5 · DiffInMeans",
      ["direction = mean of the label", "− mean of the other labels' means"],
      fill=BLUE_FILL, edge=BLUE_EDGE)
s.box(xr, by, bw, 92, "5 · PCA",
      ["direction = 1st principal component of", "the label + a balanced draw of the others"],
      fill=BLUE_FILL, edge=BLUE_EDGE)
cy = by + 92 + 40
s.arrow((xl + bw / 2, by + 92), (xl + bw / 2, cy - 18), (CX - 10, cy - 18), (CX - 10, cy - 1))
s.arrow((xr + bw / 2, by + 92), (xr + bw / 2, cy - 18), (CX + 10, cy - 18), (CX + 10, cy - 1))
s.box(X, cy, W, 92, "6 · Calibrated cosine with the annotated label",
      ["cos = cosine between the span and the label's direction",
       "z = (cos − t) / s:  t = boundary between the label and the rest,",
       "s = spread of the cosines"])
y1 = fy + fh; y = y1 + 26; down(s, CX, y1, y)
s.box(X, y, W, 128)
s.text(CX, y + 26, "8 · Decision per span", 14, INK, "bold")
pw, ph, gap = 176, 50, 30
px = X + (W - 3 * pw - 2 * gap) / 2
for k, (name, sub) in enumerate([("consistent", "both methods support"),
                                 ("uncertain", "the methods disagree"),
                                 ("suspicious", "both methods reject")]):
    f, e = STATUS[name]
    s.box(px + k * (pw + gap), y + 40, pw, ph, name, [sub], fill=f, edge=e, tsize=13.5, lsize=12)
s.text(CX, y + 113, "not consistent → suggested label = the best other label under DiffInMeans",
       12.5, INK2)
y1 = y + 128; y = y1 + 26; down(s, CX, y1, y)
s.box(X, y, W, 74, "9–11 · Checks",
      ["the same decision at every candidate layer · held-out AUC and 7-way accuracy",
       "agreement between two models → review shortlist"])
s.h = y + 74 + 22
s.save("overview.svg")

# --------------------------------------------------------------------------- 2. cross-fitting
s = Svg(760, 262)
rows = [("S^{(1)}", "F_{1}", "F_{0}", "94,666"), ("S^{(0)}", "F_{0}", "F_{1}", "95,460")]
for r, (samp, src, tgt, n) in enumerate(rows):
    y = 22 + r * 104
    s.box(20, y, 200, 84, f"Fit sample {samp}",
          [f"drawn from fold {src}", "1,000 spans per label"])
    s.arrow((220, y + 42), (269, y + 42))
    s.box(270, y, 220, 84, f"Fit on {samp}",
          ["μ, d^{dim} and d^{pca} for all 7 labels", "thresholds t, scales s"],
          fill=BLUE_FILL, edge=BLUE_EDGE)
    s.arrow((490, y + 42), (539, y + 42))
    s.box(540, y, 200, 84, f"Score fold {tgt}",
          [f"all {n} spans", "z for 7 labels × 2 methods"])
s.text(380, 244, "Every span is scored by directions fit on traces it does not belong to.",
       12.5, INK2)
s.save("crossfit.svg")

# ------------------------------------------------------------------------- 3. one span's verdict
s = Svg(760, 870)
CX, W = 380, 460
X = CX - W / 2
y = 22
s.box(X, y, W, 58, "Span i, annotated y_{i}", ['e.g. "Let me check.", annotated verifying'])
y1 = y + 58; y = y1 + 24; down(s, CX, y1, y)
s.box(X, y, W, 58, "x_{i} = h_{l*}(b_{i})", ["hidden state at the span's last token, layer l*"])
y1 = y + 58; y = y1 + 24; down(s, CX, y1, y)
s.box(X, y, W, 58, "u_{i} = (x_{i} − μ) / ‖x_{i} − μ‖",
      ["centered on the balanced mean, unit length"])
y1 = y + 58
by = y1 + 44
bw = 300
xl, xr = 60, 760 - 60 - bw
s.arrow((CX, y1), (CX, by - 18), (xl + bw / 2, by - 18), (xl + bw / 2, by - 1))
s.arrow((CX, by - 18), (xr + bw / 2, by - 18), (xr + bw / 2, by - 1))
for x, name, zname, ex in [(xl, "DiffInMeans", "ζ_{dim}", "(0.072 − 0.134) / 0.254 = −0.24"),
                           (xr, "PCA", "ζ_{pca}", "(−0.029 − 0.110) / 0.320 = −0.43")]:
    s.box(x, by, bw, 108, name,
          ["cos = u_{i} · d_{yᵢ}", f"{zname} = (cos − t_{{yᵢ}}) / s_{{yᵢ}}", f"example: {ex}"],
          fill=BLUE_FILL, edge=BLUE_EDGE, line_colors={0: INK, 1: INK})
# decision grid
gy = by + 108 + 88
cw, chh = 210, 62
gx = CX - cw - 4 + 50
fx0, fx1 = gx - 130, gx + 2 * cw + 8 + 24
fy0, fy1 = gy - 40, gy + 2 * chh + 8 + 18
s.box(fx0, fy0, fx1 - fx0, fy1 - fy0, fill="#ffffff", edge=BORDER)
s.text(fx0 + 14, fy0 + 24, "Decision", 14, INK, "bold", anchor="start")
gcx = (fx0 + fx1) / 2
s.arrow((xl + bw / 2, by + 108), (xl + bw / 2, fy0 - 24), (gcx - 10, fy0 - 24), (gcx - 10, fy0 - 1))
s.arrow((xr + bw / 2, by + 108), (xr + bw / 2, fy0 - 24), (gcx + 10, fy0 - 24), (gcx + 10, fy0 - 1))
s.text(gx + cw / 2, gy - 10, "ζ_{pca} ≥ 0", 13, INK, "bold")
s.text(gx + cw + 8 + cw / 2, gy - 10, "ζ_{pca} < 0", 13, INK, "bold")
s.text(gx - 14, gy + chh / 2 + 5, "ζ_{dim} ≥ 0", 13, INK, "bold", anchor="end")
s.text(gx - 14, gy + chh + 8 + chh / 2 + 5, "ζ_{dim} < 0", 13, INK, "bold", anchor="end")
cells = [[("consistent", "both support y_i"), ("uncertain", "reason: dim_only")],
         [("uncertain", "reason: pca_only"), ("suspicious", 'both reject · "Let me check."')]]
for r in range(2):
    for c in range(2):
        name, sub = cells[r][c]
        f, e = STATUS[name]
        s.box(gx + c * (cw + 8), gy + r * (chh + 8), cw, chh, name, [sub.replace("y_i", "y_{i}")],
              fill=f, edge=e, tsize=13.5, lsize=12)
y1 = fy1
y = y1 + 28
s.arrow((gcx, y1), (gcx, y - 1))
s.box(110, y, 540, 74, "If not consistent: suggested label",
      ["ĉ_{i} = argmax over c ≠ y_{i} of the DiffInMeans score z_{i,c}",
       "example: reflecting, z = (0.508 − 0.154) / 0.260 = 1.36"],
      line_colors={0: INK})
s.h = y + 74 + 22
s.save("decision.svg")

# --------------------------------------------------------------------------- 4. calibration
s = Svg(760, 324)
lo, hi, x0, x1 = -0.55, 0.85, 60, 720
fx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
base, amp = 232, 140
q, p, sd = -0.03, 0.30, 0.16
t = (p + q) / 2


def curve(mu, color, opacity):
    pts = [(fx(v), base - amp * math.exp(-((v - mu) / sd) ** 2 / 2))
           for v in [lo + k * (hi - lo) / 200 for k in range(201)]]
    d = "M" + " L".join(f"{x:.1f},{yv:.1f}" for x, yv in pts)
    s.add(f'<path d="{d} L{x1},{base} L{x0},{base} Z" fill="{color}" fill-opacity="{opacity}" '
          f'stroke="none"/>')
    s.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')


s.add(f'<rect x="{fx(t):.1f}" y="40" width="{x1 - fx(t):.1f}" height="{base - 40}" '
      f'fill="{BLUE_FILL}"/>')
curve(q, "#8f8f8f", 0.12)
curve(p, BLUE, 0.12)
s.add(f'<line x1="{x0}" y1="{base}" x2="{x1}" y2="{base}" stroke="#9a9a9a" stroke-width="1.2"/>')
for v, lab in [(-0.4, "−0.4"), (-0.2, "−0.2"), (0, "0"), (0.2, "0.2"), (0.4, "0.4"), (0.6, "0.6"),
               (0.8, "0.8")]:
    s.add(f'<line x1="{fx(v):.1f}" y1="{base}" x2="{fx(v):.1f}" y2="{base + 5}" stroke="#9a9a9a"/>')
    s.text(fx(v), base + 19, lab, 11.5, INK2)
s.text((x0 + x1) / 2, base + 80, "cosine between a span and the direction of label c", 12.5, INK2)
for v, color, dash in [(q, "#6f6f6f", "5 4"), (p, BLUE, "5 4"), (t, INK, None)]:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s.add(f'<line x1="{fx(v):.1f}" y1="56" x2="{fx(v):.1f}" y2="{base}" stroke="{color}" '
          f'stroke-width="1.6"{d}/>')
s.text(fx(q) - 6, 70, "q_{c}: mean over the other labels", 12.5, INK, anchor="end")
s.text(fx(p) + 6, 70, "p_{c}: mean of label c", 12.5, INK, anchor="start")
s.text(fx(t), 50, "t_{c} = (p_{c} + q_{c}) / 2  (boundary)", 12.5, INK, "bold")
s.text(fx(q - 0.30), 150, "spans of other labels", 12.5, INK2, anchor="end")
s.text(fx(p + 0.30), 150, "spans of label c", 12.5, INK2, anchor="start")
ya = base + 42
for v in (t, t + 0.25):
    s.add(f'<line x1="{fx(v):.1f}" y1="{base + 26}" x2="{fx(v):.1f}" y2="{ya + 6}" stroke="{INK2}" '
          f'stroke-dasharray="2 3"/>')
s.add(f'<path d="M{fx(t) + 2:.1f},{ya} L{fx(t + 0.25) - 2:.1f},{ya}" stroke="{INK}" '
      f'stroke-width="1.3" marker-end="url(#arr)"/>')
s.text(fx(t + 0.25) + 8, ya + 4, "s_{c}: one unit of z", 12.5, INK, anchor="start")
s.text(fx(t) - 8, 218, "z < 0", 12.5, INK, "bold", anchor="end")
s.text(fx(t) + 8, 218, "z > 0", 12.5, INK, "bold", anchor="start")
s.text(x0, 24, "Schematic: illustrative curves, not measured data", 11.5, INK2, anchor="start")
s.save("calibration.svg")
print("written:", sorted(p.name for p in OUT.glob("*.svg")))
