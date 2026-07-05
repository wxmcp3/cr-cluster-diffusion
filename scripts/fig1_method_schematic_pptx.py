"""Editable PPTX version of Figure 1 (method schematic).

One 16:9 slide, all native shapes: rounded-rectangle panels, oval atoms,
thin-line bonds, straight/orthogonal connectors with arrowheads, freeform
curves. Feedback arrows are routed as right-angle segment chains in
separate horizontal channels so they no longer tangle.
"""
import numpy as np
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE as MSO_LINE
from pptx.oxml.ns import qn

rng = np.random.default_rng(7)

# ── colours ─────────────────────────────────────────────────────────
def C(h): return RGBColor.from_string(h)
C1e, C1f = C('546E7A'), C('ECEFF1')
C2e, C2f = C('1565C0'), C('E3F2FD')
C3e, C3f = C('5E35B1'), C('EDE7F6')
C4e, C4f = C('00695C'), C('E0F2F1')
C5e, C5f = C('2E7D32'), C('E8F5E9')
PINKe, PINKf = C('D81B60'), C('FCE4EC')
ORe, ORf = C('E65100'), C('FFF3E0')
ATOM, ATOM_E = C('5C9BD6'), C('1A4E7E')
GRAY = C('455A64')
LGRAY = C('90A4AE')

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
slide = prs.slides.add_slide(prs.slide_layouts[6])
SH = slide.shapes

I = Inches

# ── helpers ─────────────────────────────────────────────────────────
def add_tail(conn, color, w_pt, dash=None, arrow=True):
    conn.line.color.rgb = color
    conn.line.width = Pt(w_pt)
    if dash:
        conn.line.dash_style = dash
    if arrow:
        ln = conn.line._get_or_add_ln()
        te = ln.makeelement(qn('a:tailEnd'),
                            {'type': 'triangle', 'w': 'med', 'len': 'med'})
        ln.append(te)
    return conn

def line(x0, y0, x1, y1, color, w_pt=1.5, arrow=False, dash=None):
    c = SH.add_connector(MSO_CONNECTOR.STRAIGHT, I(x0), I(y0), I(x1), I(y1))
    return add_tail(c, color, w_pt, dash, arrow)

def path(points, color, w_pt=2.0, dash=None):
    """Right-angle multi-segment arrow; arrowhead on the last segment."""
    for k in range(len(points) - 1):
        (x0, y0), (x1, y1) = points[k], points[k + 1]
        line(x0, y0, x1, y1, color, w_pt,
             arrow=(k == len(points) - 2), dash=dash)

def panel(x, y, w, h, fill, edge, title, tfs=13):
    sp = SH.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(x), I(y), I(w), I(h))
    sp.adjustments[0] = 0.06
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    sp.line.color.rgb = edge; sp.line.width = Pt(1.6)
    sp.shadow.inherit = False
    tb = SH.add_textbox(I(x), I(y + 0.04), I(w), I(0.34))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title
    r.font.size = Pt(tfs); r.font.bold = True; r.font.color.rgb = edge
    r.font.name = 'Calibri'
    return sp

def text(x, y, w, h, runs, fs=9, color=GRAY, align=PP_ALIGN.CENTER,
         bold=False, italic=False):
    """runs: str, or list of (txt, {'sub':True,'bold':..,'color':..})"""
    tb = SH.add_textbox(I(x), I(y), I(w), I(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if isinstance(runs, str):
        runs = [[(runs, {})]]
    elif runs and isinstance(runs[0], tuple):
        runs = [runs]
    for li, lruns in enumerate(runs):
        p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
        p.alignment = align
        for txt, st in lruns:
            r = p.add_run(); r.text = txt
            r.font.size = Pt(st.get('fs', fs))
            r.font.bold = st.get('bold', bold)
            r.font.italic = st.get('italic', italic)
            r.font.color.rgb = st.get('color', color)
            r.font.name = 'Calibri'
            if st.get('sub'):
                r.font._rPr.set('baseline', '-25000')
    return tb

def EF(extra='', **st):
    """runs for E_form with subscript."""
    return [('E', st), ('form', {**st, 'sub': True})] + ([(extra, st)] if extra else [])

def cluster(P, cx, cy, s, jitter=0.0, bonds=True, fill=ATOM, edge=ATOM_E,
            r=0.034, cut=0.62, alpha_fill=None):
    Q = P * s
    if jitter > 0:
        Q = Q + rng.normal(0, jitter * s, Q.shape)
    if bonds:
        for i in range(len(Q)):
            for j in range(i + 1, len(Q)):
                if np.hypot(*(Q[i] - Q[j])) < cut * s:
                    line(cx + Q[i, 0], cy + Q[i, 1], cx + Q[j, 0], cy + Q[j, 1],
                         LGRAY, 0.75)
    for i in range(len(Q)):
        o = SH.add_shape(MSO_SHAPE.OVAL, I(cx + Q[i, 0] - r), I(cy + Q[i, 1] - r),
                         I(2 * r), I(2 * r))
        o.fill.solid(); o.fill.fore_color.rgb = fill
        o.line.color.rgb = edge; o.line.width = Pt(0.75)
        o.shadow.inherit = False

def load2d(path_):
    L = open(path_).read().strip().splitlines()
    n = int(L[0])
    X = np.array([[float(x) for x in l.split()[1:4]] for l in L[2:2 + n]])
    X -= X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    return P / np.abs(P).max()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SDIR = os.path.join(ROOT, 'supplementary', 'structures')
C13 = load2d(f'{SDIR}/Cr13_train_best.xyz')
C17 = load2d(f'{SDIR}/Cr17_train_best.xyz')
C20 = load2d(f'{SDIR}/Cr20_DDPM_best_1.xyz')
C23 = load2d(f'{SDIR}/Cr23_DDPM_best_1.xyz')

def freeform(pts, color, w_pt=1.8):
    fb = SH.build_freeform(Emu(I(pts[0][0])), Emu(I(pts[0][1])), scale=1.0)
    fb.add_line_segments([(Emu(I(x)), Emu(I(y))) for x, y in pts[1:]],
                         close=False)
    sp = fb.convert_to_shape()
    sp.fill.background()
    sp.line.color.rgb = color; sp.line.width = Pt(w_pt)
    sp.shadow.inherit = False
    return sp

# ════════════════════════════════════════════════════════════════════
# TOP ROW
# ════════════════════════════════════════════════════════════════════
TY, THh = 0.30, 2.85

# ── (1) training data ──
panel(0.22, TY, 1.95, THh, C1f, C1e, 'Training data', 11.5)
cluster(C13, 0.70, 1.05, 0.34)
cluster(C17, 1.62, 1.05, 0.34)
cluster(C20, 0.70, 1.92, 0.35)
cluster(C23, 1.62, 1.92, 0.35)
text(0.28, 2.46, 1.83, 0.62,
     [[('QCD Cr clusters', {})],
      [('2097 structures, N = 3\u201325', {})],
      EF(' labels')], fs=8)
line(2.22, 1.72, 2.37, 1.72, GRAY, 2.4, arrow=True)

# ── (2) diffusion model ──
panel(2.42, TY, 3.50, THh, C2f, C2e, 'Equivariant diffusion model', 12)
strip_y = 1.22
for k, (sx, sg) in enumerate(zip([2.92, 3.64, 4.36, 5.08],
                                  [0.0, 0.10, 0.22, 0.40])):
    cluster(C13, sx, strip_y, 0.30, jitter=sg, bonds=(k == 0))
text(2.78, 1.62, 0.30, 0.2, [[('x', {'bold': True}), ('0', {'sub': True, 'bold': True})]], fs=10)
text(4.95, 1.62, 0.30, 0.2, [[('z', {'bold': True}), ('T', {'sub': True, 'bold': True})]], fs=10)
line(3.22, 0.78, 4.78, 0.78, LGRAY, 1.4, arrow=True)
text(3.10, 0.55, 1.80, 0.2, 'forward diffusion (training)', fs=8, color=LGRAY)
line(4.78, 1.95, 3.22, 1.95, C2e, 1.8, arrow=True)
text(2.92, 2.05, 2.30, 0.2,
     [[('learned reverse denoising  \u03b5\u0302(z', {}),
       ('t', {'sub': True}), (', t, c)', {})]], fs=8.5, color=C2e)
for k in range(3):
    pl = SH.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                      I(2.62 + 0.10 * k), I(2.32 + 0.075 * k), I(0.95), I(0.40))
    pl.adjustments[0] = 0.25
    pl.fill.solid(); pl.fill.fore_color.rgb = C('FFFFFF')
    pl.line.color.rgb = C2e; pl.line.width = Pt(1.1)
    pl.shadow.inherit = False
text(2.82, 2.50, 0.95, 0.22, 'EGNN \u00d7 6', fs=9, color=C2e, bold=True)
text(4.20, 2.36, 1.62, 0.50,
     [[('E(3)-equivariant;', {})],
      [('condition: ', {})] + EF(' (CFG)')], fs=8)
line(5.97, 1.72, 6.12, 1.72, GRAY, 2.4, arrow=True)

# ── (3) eta sampling ──
panel(6.17, TY, 2.32, THh, C3f, C3e, '\u03b7-parameterized sampling', 10.5)
bar = SH.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(6.50), I(1.00), I(1.66), I(0.07))
bar.adjustments[0] = 1.0
bar.fill.solid(); bar.fill.fore_color.rgb = C('9575CD')
bar.line.fill.background(); bar.shadow.inherit = False
k0 = SH.add_shape(MSO_SHAPE.OVAL, I(6.43), I(0.965), I(0.14), I(0.14))
k0.fill.solid(); k0.fill.fore_color.rgb = C('FFFFFF')
k0.line.color.rgb = C3e; k0.line.width = Pt(1.4); k0.shadow.inherit = False
k1 = SH.add_shape(MSO_SHAPE.OVAL, I(8.05), I(0.945), I(0.18), I(0.18))
k1.fill.solid(); k1.fill.fore_color.rgb = C3e
k1.line.color.rgb = C('FFFFFF'); k1.line.width = Pt(1.4); k1.shadow.inherit = False
text(6.20, 0.58, 0.70, 0.36, [[('\u03b7 = 0', {})], [('DDIM', {})]], fs=8, color=C('9575CD'))
text(7.70, 0.58, 0.95, 0.36, [[('\u03b7 = 1', {'bold': True})],
                               [('DDPM (default)', {'bold': True})]], fs=8, color=C3e)
t = np.linspace(0, 1, 36)
xs_tr = 6.48 + 1.40 * t
base = 2.55 - 0.92 * (1 - t) ** 1.5
freeform(list(zip(xs_tr, base)), C('B39DDB'), 1.9)
noisy = base + np.convolve(rng.normal(0, 0.085, 36), np.ones(4) / 4, 'same') * (1 - t)
freeform(list(zip(xs_tr, noisy)), C3e, 1.7)
text(6.30, 2.10, 0.55, 0.18, '\u03b7 = 0', fs=7.5, color=C('9575CD'))
text(7.32, 1.44, 0.55, 0.18, '\u03b7 = 1', fs=7.5, color=C3e)
cluster(C13, 8.12, 2.52, 0.20)
text(6.25, 2.84, 2.16, 0.22, '250 reverse steps, per-step CoM projection',
     fs=7.5)
line(8.54, 1.72, 8.69, 1.72, GRAY, 2.4, arrow=True)

# ── (4) screen + relax ──
panel(8.74, TY, 2.32, THh, C4f, C4e, 'Screen + relax', 11.5)
fun = SH.add_shape(MSO_SHAPE.TRAPEZOID, I(8.96), I(1.02), I(0.80), I(0.55))
fun.rotation = 180
fun.fill.solid(); fun.fill.fore_color.rgb = C('FFFFFF')
fun.line.color.rgb = C4e; fun.line.width = Pt(1.3); fun.shadow.inherit = False
for _ in range(13):
    ox = 8.95 + rng.random() * 0.80
    oy = 0.58 + rng.random() * 0.36
    o = SH.add_shape(MSO_SHAPE.OVAL, I(ox), I(oy), I(0.065), I(0.065))
    o.fill.solid(); o.fill.fore_color.rgb = ATOM
    o.line.color.rgb = ATOM_E; o.line.width = Pt(0.5); o.shadow.inherit = False
for kk in range(3):
    o = SH.add_shape(MSO_SHAPE.OVAL, I(9.33), I(1.64 + 0.155 * kk), I(0.065), I(0.065))
    o.fill.solid(); o.fill.fore_color.rgb = ATOM
    o.line.color.rgb = ATOM_E; o.line.width = Pt(0.5); o.shadow.inherit = False
text(8.80, 2.14, 1.12, 0.40,
     [[('SP pre-screen', {})], [('(\u224870% saved)', {})]], fs=8)
rx, ry = 10.42, 1.10
cluster(C17, rx, ry, 0.21, jitter=0.06, bonds=False)
for ang in (0.6, 2.2, 3.9, 5.3):
    line(rx + 0.14 * np.cos(ang), ry + 0.14 * np.sin(ang),
         rx + 0.24 * np.cos(ang), ry + 0.24 * np.sin(ang), C4e, 1.0, arrow=True)
text(9.96, 0.50, 1.05, 0.2, 'BFGS (MACE)', fs=8)
line(rx, ry + 0.30, rx, ry + 0.50, C4e, 1.5, arrow=True)
cluster(C17, rx, ry + 0.85, 0.20)
text(8.82, 2.80, 2.16, 0.24,
     [[('strict filter: converged, d', {}), ('min', {'sub': True}),
       (', ', {})] + EF()], fs=7.5)
line(11.11, 1.72, 11.26, 1.72, GRAY, 2.4, arrow=True)

# ── (5) ranked candidates ──
panel(11.31, TY, 1.80, THh, C5f, C5e, 'Ranked candidates', 10.5)
for kk, (cl, blen, bc) in enumerate(zip([C13, C20, C23],
                                         [0.92, 0.70, 0.48],
                                         ['2E7D32', '58A05B', '8CC096'])):
    yy = 0.98 + 0.62 * kk
    cluster(cl, 11.62, yy, 0.18)
    bar2 = SH.add_shape(MSO_SHAPE.RECTANGLE, I(11.88), I(yy - 0.075),
                        I(blen), I(0.15))
    bar2.fill.solid(); bar2.fill.fore_color.rgb = C(bc)
    bar2.line.fill.background(); bar2.shadow.inherit = False
text(11.40, 2.82, 1.62, 0.2, [[('lowest ', {})] + EF(' first')], fs=8)

# ════════════════════════════════════════════════════════════════════
# BOTTOM ROW
# ════════════════════════════════════════════════════════════════════
BYr, BHr = 4.52, 2.70
panel(0.55, BYr, 5.80, BHr, PINKf, PINKe, 'Adaptive guidance search', 14)

px, py, pw, ph = 1.10, 5.32, 2.85, 1.42
pr = SH.add_shape(MSO_SHAPE.RECTANGLE, I(px), I(py), I(pw), I(ph))
pr.fill.solid(); pr.fill.fore_color.rgb = C('FFFFFF')
pr.line.color.rgb = C('B0BEC5'); pr.line.width = Pt(1.0)
pr.shadow.inherit = False
xx = np.linspace(0.04, 0.96, 30)
cy_ = py + ph - 0.30 - (ph - 0.60) * ((xx - 0.62) ** 2) / 0.40
cy_ = np.clip(cy_, py + 0.15, py + ph - 0.15)
freeform(list(zip(px + xx * pw, cy_)), C('F48FB1'), 1.7)
for sxx in (0.10, 0.35, 0.80, 0.94):
    yy = float(np.interp(sxx, xx, cy_))
    o = SH.add_shape(MSO_SHAPE.OVAL, I(px + sxx * pw - 0.045), I(yy - 0.045),
                     I(0.09), I(0.09))
    o.fill.solid(); o.fill.fore_color.rgb = C('AD1457')
    o.line.fill.background(); o.shadow.inherit = False
hc = [0.80, 0.71, 0.655, 0.625]
for a, b in zip(hc[:-1], hc[1:]):
    ya = float(np.interp(a, xx, cy_)); yb = float(np.interp(b, xx, cy_))
    line(px + a * pw, ya - 0.07, px + b * pw, yb - 0.07, PINKe, 1.2, arrow=True)
st = SH.add_shape(MSO_SHAPE.STAR_5_POINT, I(px + 0.62 * pw - 0.10),
                  I(float(np.interp(0.62, xx, cy_)) - 0.10), I(0.20), I(0.20))
st.fill.solid(); st.fill.fore_color.rgb = PINKe
st.line.color.rgb = C('FFFFFF'); st.line.width = Pt(0.75)
st.shadow.inherit = False
text(px, py + ph + 0.05, pw, 0.2, 'conditioning target c', fs=8.5)
ylab = text(0.42, 5.62, 1.4, 0.2, [EF(' (best relaxed)')], fs=8.5)
ylab.rotation = 270
text(4.18, 5.42, 2.05, 1.10,
     [[('coarse scan (\u25cf)', {})],
      [('then hill-climb with', {})],
      [('adaptive step size (\u2605)', {})]],
     fs=10, color=PINKe, align=PP_ALIGN.LEFT)

panel(6.75, BYr, 6.36, BHr, ORf, ORe, 'Diffusion basin hopping', 14)
bh_y = 5.72
seqx = [7.45, 8.85, 10.25, 11.65]
cluster(C23, seqx[0], bh_y, 0.29)
cluster(C23, seqx[1], bh_y, 0.29, jitter=0.22, bonds=False)
cluster(C23, seqx[2], bh_y, 0.29, jitter=0.05, bonds=False)
cluster(C23, seqx[3], bh_y, 0.29)
for a, b, lab in [(0, 1, [[('forward noise', {})],
                           [('t \u2208 {200, 300, 400}', {})]]),
                  (1, 2, [[('stochastic', {})], [('denoise', {})]]),
                  (2, 3, [[('relax', {})]])]:
    line(seqx[a] + 0.34, bh_y, seqx[b] - 0.34, bh_y, ORe, 1.7, arrow=True)
    text((seqx[a] + seqx[b]) / 2 - 0.62, bh_y - 0.66, 1.24, 0.40,
         lab, fs=8.5, color=ORe)
text(seqx[0] - 0.62, bh_y + 0.42, 1.24, 0.40,
     [[('best relaxed', {})], [('structure', {})]], fs=8.5)
text(seqx[3] - 0.70, bh_y + 0.42, 1.40, 0.40,
     [[('accept if', {})], EF(' improves')], fs=8.5)
line(seqx[3], 6.86, seqx[0], 6.86, ORe, 1.4, arrow=True, dash=MSO_LINE.DASH)
text(9.20, 6.92, 0.7, 0.2, 'iterate', fs=8, color=ORe)

# ════════════════════════════════════════════════════════════════════
# FEEDBACK PATHS (orthogonal channels)
# ════════════════════════════════════════════════════════════════════
# pink: optimized target c  (CFG panel -> sampling)
path([(2.00, 4.52), (2.00, 3.50), (6.55, 3.50), (6.55, 3.15)], PINKe, 2.0)
text(2.55, 3.24, 1.70, 0.2, 'optimized target c', fs=9, color=PINKe,
     align=PP_ALIGN.LEFT)
# pink: relaxed E_form  (screen+relax -> CFG panel)
path([(9.30, 3.15), (9.30, 3.93), (3.80, 3.93), (3.80, 4.52)], PINKe, 2.0)
text(4.55, 3.66, 1.40, 0.2, [EF(' (relaxed)')], fs=9, color=PINKe,
     align=PP_ALIGN.LEFT)
# orange: new noised trajectories (BH panel -> sampling)
path([(7.30, 4.52), (7.30, 3.62), (8.10, 3.62), (8.10, 3.15)], ORe, 2.0)
text(6.36, 3.98, 0.92, 0.40,
     [[('new', {})], [('trajectories', {})]], fs=8.5, color=ORe,
     align=PP_ALIGN.RIGHT)
# orange: best structures (ranked -> BH panel)
path([(12.30, 3.15), (12.30, 4.10), (11.65, 4.10), (11.65, 4.52)], ORe, 2.0)
text(12.40, 3.42, 0.90, 0.40,
     [[('best', {})], [('structures', {})]], fs=8.5, color=ORe,
     align=PP_ALIGN.LEFT)

prs.save(os.path.join(ROOT, 'output', 'fig1_method_schematic.pptx'))
print('saved pptx')
