"""Shared look of the paper figures: IEEE two-column width, Inter as embedded TrueType, classic print colours.
Each script reads its data from this folder and writes its PDF beside itself, for example: python fig3_compare.py"""
import os, sys, glob, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle, Wedge, PathPatch, Ellipse
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + '/../code')                                                     # names.py and traits.py
for _f in glob.glob(HERE + '/fonts/Inter-*.ttf'):
    fm.fontManager.addfont(_f)
_W = {'Regular': 400, 'Medium': 500, 'SemiBold': 600, 'Bold': 700, 'Italic': 400}
fm.fontManager.ttflist = [e for e in fm.fontManager.ttflist if e.name not in ('Inter', 'Inter Display')
                          or (e.fname.startswith(HERE) and e.weight == _W[os.path.basename(e.fname)[6:-4]])]

W = 516 / 72.27                                                                          # inches, \\textwidth of IEEEtran (516 pt)
INK, NAVY, BLUE, SKY, MIST = '#1C2431', '#1F3A5F', '#3A6EA5', '#8DB3D3', '#DCE8F2'
BRICK, CORAL, BLUSH = '#B23A2B', '#D9826B', '#F7E4DD'
OCHRE, GOLD, CREAM = '#C98A1B', '#E7BE62', '#FBF3DF'
TEAL, SAGE, MINT, MOSS = '#2C7A73', '#93BFAF', '#E2F0EB', '#5B8F6B'
PLUM, LILAC, HAZE = '#6A4C7C', '#B39BC4', '#EEE8F3'
GREY, SILVER, FOG = '#69707C', '#B9BFC9', '#F0F2F5'
WARM = LinearSegmentedColormap.from_list('warm', ['#FFFBF2', '#F9E7BF', '#EFC477', '#DE9147', '#BF5338', '#84293A', '#45193A'])
COOL = LinearSegmentedColormap.from_list('cool', ['#F8FBFD', '#D6E5F1', '#A3C5DF', '#649DC6', '#34719F', '#1F4C78', '#132E4C'])
DIVE = LinearSegmentedColormap.from_list('dive', ['#1F4C78', '#5B93BF', '#B5D0E4', '#F7F5F0', '#F0C9A6', '#D07A55', '#8E2B2B'])
JADE = LinearSegmentedColormap.from_list('jade', ['#F7FBF9', '#D3E8E0', '#98C7B9', '#55A091', '#2C7A73', '#174E4C'])

FS, FL, FT = 8.0, 8.4, 8.8                                                               # ticks and notes, axis labels, panel titles; body text is 10 pt
plt.rcParams.update({'font.family': 'Inter', 'font.size': FS, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic',
                     'mathtext.bf': 'Inter:bold', 'axes.labelsize': FL, 'axes.titlesize': FT, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.edgecolor': '#4A5160',
                     'axes.linewidth': .7, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.8,
                     'axes.labelpad': 1.2, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': .5, 'legend.borderaxespad': .2, 'legend.labelspacing': .28, 'legend.columnspacing': .9,
                     'axes.axisbelow': True, 'hatch.linewidth': .5})


def tint(c, a=.85):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * a)


def shade(c, a=.25):
    return tuple(np.array(to_rgb(c)) * (1 - a))


def lum(c):
    return float(np.dot([.2126, .7152, .0722], [v / 12.92 if v <= .03928 else ((v + .055) / 1.055) ** 2.4 for v in to_rgb(c)]))


def on(c):
    """ink or white, whichever reads better on colour c (WCAG contrast)"""
    return 'white' if 1.05 / (lum(c) + .05) > (lum(c) + .05) / (lum(INK) + .05) else INK


def dark(c, bg=.90, r=4.6):
    """the same hue, darkened until text in it reaches contrast r on a light ground of luminance bg"""
    a = 0.
    while (bg + .05) / (lum(shade(c, a)) + .05) < r:
        a += .02
    return shade(c, a)


def fig(h):
    assert W / h >= 21 / 9 - 1e-9, 'flatter than 21:9 is required'
    return plt.figure(figsize=(W, h), facecolor='white')


def axes(f, x, y, w, h, **k):
    """position in inches from the lower left corner"""
    H = f.get_figheight()
    return f.add_axes([x / W, y / H, w / W, h / H], **k)


def letter(f, x, y, s, t=None, dx=.125, **k):
    H = f.get_figheight()
    f.text(x / W, y / H, f'({s})', fontsize=FT, fontweight='bold', va='baseline', ha='left', color=NAVY)
    if t:
        f.text((x + dx + .06) / W, y / H, t, fontsize=FT, fontweight='medium', va='baseline', ha='left', **k)


def save(f, name):
    """vector file beside this script; a PNG of the same size goes to $FIG_PREVIEW when that is set"""
    f.savefig(f'{HERE}/{name}.pdf')
    if os.environ.get('FIG_PREVIEW'):
        f.savefig(f"{os.environ['FIG_PREVIEW']}/{name}.png", dpi=360)
    plt.close(f)


def check(f, name, lo=7.6, hi=10.):
    """Overlapping texts, texts outside the canvas, sizes outside [lo, hi] points."""
    f.canvas.draw()
    r = f.canvas.get_renderer()
    B = f.bbox
    T = [t for t in f.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and t.get_gid() != 'rim']
    bb = []
    for t in T:
        b = t.get_window_extent(r)
        if b.width > 0 and b.height > 0:
            bb.append((t.get_text().replace('\n', '/')[:34], b, t.get_fontsize()))
    p = f.dpi / 72
    bad = []
    for i, (s, b, z) in enumerate(bb):
        if b.x0 < -1 or b.y0 < -1 or b.x1 > B.x1 + 1 or b.y1 > B.y1 + 1:
            bad.append(f'outside: {s}')
        if not lo - 1e-6 <= z <= hi:
            bad.append(f'size {z}: {s}')
        for s2, b2, _ in bb[i + 1:]:
            ox, oy = min(b.x1, b2.x1) - max(b.x0, b2.x0), min(b.y1, b2.y1) - max(b.y0, b2.y0)
            if ox > .8 * p and oy > 1.6 * p:
                bad.append(f'overlap: {s} | {s2}')
    print(f'{name}: {25.4 * W:.1f} x {25.4 * f.get_figheight():.1f} mm, ratio {W / f.get_figheight():.2f}, {len(bb)} texts, sizes {min(z for *_, z in bb)}-{max(z for *_, z in bb)} pt,', 'clean' if not bad else bad)
