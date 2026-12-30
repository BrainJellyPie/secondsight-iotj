"""Stand-alone diagram of SecondSight; thumbnails show one public meter and eight reference buildings."""
from figkit import *
from matplotlib.colors import ListedColormap

D = np.load(HERE + '/method_thumbs.npz')
H = 2.54
f = fig(H)
ax = f.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W), ax.set_ylim(0, H), ax.axis('off')
RED, BLU, PLU, OCH, TEA, GRY = [dark(c) for c in (BRICK, BLUE, PLUM, OCHRE, TEAL, GREY)]


def box(x, y, w, h, c, a=.88, lw=.8, r=.05, z=1, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=tint(c, a), ec=c, lw=lw, zorder=z, ls=ls))


def txt(x, y, s, fs=8., c=INK, ha='center', va='center', w='normal', z=9, **k):
    ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=z, **k)


def title(x, y, n, s, c):
    ax.add_patch(Circle((x + .075, y), .076, fc=tint(c, .72), ec=c, lw=.9, zorder=8))
    txt(x + .075, y - .003, str(n), 8., dark(c, .55), w='bold')
    txt(x + .178, y, s, 8.4, INK, ha='left', w='medium')


def wire(a, b, c, lw=.8, al=1., bend=.5, z=2, ls='-', d='h'):
    (x0, y0), (x1, y1) = a, b
    m = (x1 - x0) * bend if d == 'h' else (y1 - y0) * bend
    P = [(x0, y0), (x0 + m, y0), (x1 - m, y1), (x1, y1)] if d == 'h' else [(x0, y0), (x0, y0 + m), (x1, y1 - m), (x1, y1)]
    ax.add_patch(PathPatch(Path(P, [1, 4, 4, 4]), fc='none', ec=c, lw=lw, alpha=al, zorder=z, ls=ls, capstyle='round'))


def head(x, y, c, d='r', s=.05, z=7):
    q = {'r': [(0, 0), (-s, s * .6), (-s, -s * .6)], 'l': [(0, 0), (s, s * .6), (s, -s * .6)], 'd': [(0, 0), (s * .6, s), (-s * .6, s)], 'u': [(0, 0), (s * .6, -s), (-s * .6, -s)]}[d]
    ax.add_patch(Polygon([(x + a, y + b) for a, b in q], closed=True, fc=c, ec=c, lw=.3, zorder=z, joinstyle='round'))


def flow(a, b, c, lw=1.4, bend=.5, d='h', h=None, **k):
    wire(a, b, c, lw, bend=bend, d=d, z=6, **k)
    head(b[0], b[1], c, h or ('r' if d == 'h' else 'd'))


# ---- lanes: target above, other buildings below ----------------------------------------------------------------------------------------------
yS, yT, hl, top = .03, 1.265, 1.07, 2.335
box(.03, yT, 3.02, hl, BRICK, .955, .7, .06)
box(.03, yS, 3.02, hl, BLUE, .945, .7, .06)
box(3.15, yS, 1.22, top - yS, PLUM, .935, .8, .06)
box(4.47, yT, 1.31, hl, BRICK, .955, .7, .06)
box(4.47, yS, 1.31, hl, BLUE, .945, .7, .06)
box(5.88, .985, 1.23, top - .985, OCHRE, .92, .8, .06)
box(5.88, yS, 1.23, .895, TEAL, .93, .8, .06)
yt, y1, y2, y3, y4 = 2.445, 2.25, 1.345, 1.015, .11                                       # titles; label rows of the two lanes
title(.03, yt, 1, 'Meter and past weeks', BRICK)
title(1.50, yt, 2, 'Traits, ranks, sentences', BRICK)
title(3.135, yt, 3, 'Forecast model', PLUM)
title(4.485, yt, 4, 'Simulated weeks', BRICK)
title(5.88, yt, 5, 'Choice of the set', OCHRE)

# ---- 1 target meter: past weeks as cards ------------------------------------------------------------------------------------------------
Q = D['cards']                                                                           # weeks x 7 x 24
n = len(Q)
cy, ch = 1.735, .43
for i in range(n):
    x, y = .11 + .052 * i, cy - .049 * i
    ax.imshow(Q[i], cmap=WARM, extent=[x, x + .84, y, y + ch], aspect='auto', zorder=2 + .1 * i, interpolation='nearest', vmin=0, vmax=np.quantile(Q, .985))
    ax.add_patch(Rectangle((x, y), .84, ch, fc='none', ec=BRICK if i == n - 1 else '#B98C7C', lw=1.1 if i == n - 1 else .5, zorder=2.05 + .1 * i))
xc, yc = .11 + .052 * (n - 1), cy - .049 * (n - 1)
txt(.11, y1, 'past weeks', c=RED, ha='left')
txt(xc + .42, y2 + .085, 'this week', c=RED)

# ---- 1b reference buildings ---------------------------------------------------------------------------------------------------------------
pr = D['profiles']
cs = [NAVY, BLUE, TEAL, SKY, PLUM, OCHRE, SAGE, GREY]
for i in range(len(pr)):
    x, y = .12 + .032 * i, .09 + .086 * i
    q = pr[i] / pr[i].max() * .20
    t = np.linspace(0, .84, len(q))
    ax.fill_between(x + t, y, y + q, fc=tint(cs[i], .72), ec=cs[i], lw=.7, zorder=4 - .1 * i)
txt(.11, y3, 'reference buildings', c=BLU, ha='left')

# ---- 2 target: rank rails --------------------------------------------------------------------------------------------------------------
u, m_, s_ = D['u'], D['m'], D['s']
R = len(u)
x0, x1 = 1.40, 1.98
ys = np.linspace(2.14, 1.455, R)
txt((x0 + x1) / 2 - .02, y1, 'rank among others', c=RED)
for i in range(R):
    c = [BRICK, OCHRE, PLUM, TEAL][i % 4]
    ax.plot([x0, x1], [ys[i]] * 2, color=SILVER, lw=.6, zorder=3, solid_capstyle='round')
    a, b = np.clip([m_[i] - s_[i], m_[i] + s_[i]], .02, .98)
    ax.plot([x0 + a * (x1 - x0), x0 + b * (x1 - x0)], [ys[i]] * 2, color=tint(c, .45), lw=2.6, zorder=4, solid_capstyle='round')
    ax.scatter(x0 + m_[i] * (x1 - x0), ys[i], s=8, fc='white', ec=c, lw=.8, zorder=5)
    ax.scatter(x0 + u[i] * (x1 - x0), ys[i], s=10, fc=c, ec='white', lw=.3, zorder=6)
    wire((xc + .84, yc + .40 - .37 * i / (R - 1)), (x0 - .03, ys[i]), c, .55, .75)
ax.scatter([1.21], [y2], s=10, fc=GRY, ec='white', lw=.3, zorder=6)
txt(1.25, y2, 'now', c=GRY, ha='left')
ax.scatter([1.53], [y2], s=8, fc='white', ec=GRY, lw=.8, zorder=6)
txt(1.57, y2, 'past mean', c=GRY, ha='left')

# ---- 2b sentence compiler: trait x side x level ------------------------------------------------------------------------------------------
gx, gw = 2.235, .092
lev = np.array([.05, .1, .25, .5])
for i in range(R):
    c = [BRICK, OCHRE, PLUM, TEAL][i % 4]
    for k in range(8):
        hit = (u[i] < lev[k]) if k < 4 else (u[i] > 1 - lev[7 - k])
        ax.add_patch(Rectangle((gx + gw * k, ys[i] - .0235), gw * .84, .047, fc=tint(c, .35) if hit else 'white', ec=c if hit else SILVER, lw=.6 if hit else .4, zorder=5))
        if hit:
            wire((x1 + .02, ys[i]), (gx + gw * k, ys[i]), c, .35, .35)
txt(gx + gw * 2 - .01, y1, 'lower', c=RED)
txt(gx + gw * 6 - .01, y1, 'upper', c=RED)
txt(gx + gw * 3.32, y2, 'true this week', c=GRY)

# ---- 2c reference states: buildings x traits ---------------------------------------------------------------------------------------------
Z = D['refz']
ax.imshow(Z, cmap=DIVE, extent=[1.40, 2.02, .195, .925], aspect='auto', zorder=4, interpolation='nearest', vmin=-2.2, vmax=2.2)
ax.add_patch(Rectangle((1.40, .195), .62, .73, fc='none', ec=NAVY, lw=.6, zorder=5))
txt(1.71, y4, 'buildings by traits', c=BLU)
for i in range(len(pr)):
    wire((.98 + .032 * i, .12 + .086 * i), (1.39, .24 + .092 * i), cs[i], .6, .8)
# rank function: empirical distribution
t = np.linspace(-2.6, 2.6, 60)
g = np.exp(-t ** 2 / 2)
bx, bw = 2.24, .70
for i, (yy, c) in enumerate(((.675, BLUE), (.385, TEAL), (.095, PLUM))):
    xs = bx + (t + 2.6) / 5.2 * bw
    yb = yy + (g * (1 + .35 * np.sin(2.2 * t + 2 * i))) * .185
    ax.fill_between(xs, yy, yb, fc=tint(c, .75), ec=c, lw=.7, zorder=4)
    q = [47, 14, 36][i]
    ax.fill_between(xs[q:] if i != 1 else xs[:q], yy, yb[q:] if i != 1 else yb[:q], fc=tint(BRICK, .45), ec='none', zorder=5)
    ax.plot([xs[q]] * 2, [yy, yy + .215], color=BRICK, lw=.9, zorder=6)
    wire((2.03, .80 - .24 * i), (bx - .02, yy + .06), c, .7, .9)
txt(bx + bw * .43, y3, 'true for others', c=BLU)
wire((gx + gw * 7.80, 1.425), (bx + bw * 1.005, .685), BRICK, .7, .9, d='v', ls=(0, (2.5, 1.5)))
head(bx + bw * 1.005, .685, BRICK, 'd', .04)

# ---- 3 forecast model ---------------------------------------------------------------------------------------------------------------
mx = 3.22
labs = [('$z$', BRICK), ('$m$', OCHRE), ('$s$', TEAL), ('$\\ell$', PLUM)]
yi = [2.075, 1.835, 1.595, 1.355]
for (a, c), y in zip(labs, yi):
    ax.add_patch(Circle((mx + .10, y), .088, fc=tint(c, .78), ec=c, lw=.9, zorder=7))
    txt(mx + .10, y - .004, a, 8.8, dark(c, .70))
hid = np.linspace(2.10, 1.31, 7)
for off, al in ((.05, .35), (.025, .6), (0, 1)):                                          # three cross-fitted copies
    for y in hid:
        ax.add_patch(Circle((mx + .47 + off, y + off * .8), .034, fc='white', ec=PLUM, lw=.7, alpha=al, zorder=6 - off * 20))
for (a, c), y in zip(labs, yi):
    for y_ in hid:
        ax.plot([mx + .19, mx + .435], [y, y_], color=c, lw=.35, alpha=.6, zorder=3)
yo = [1.90, 1.49]
for y, s in zip(yo, ('$\\mu$', '$\\sigma$')):
    ax.add_patch(Circle((mx + .91, y), .098, fc=tint(BLUE, .8), ec=NAVY, lw=.9, zorder=7))
    txt(mx + .91, y - .004, s, 9., NAVY)
    for y_ in hid:
        ax.plot([mx + .51, mx + .81], [y_, y], color=PLUM, lw=.35, alpha=.55, zorder=3)
wire((mx + .10, 2.165), (mx + .91, 2.00), OCHRE, 1.1, 1, bend=.45)
head(mx + .905, 1.998, OCHRE, 'd', .045)
txt(mx + .54, y1, 'return to average', c=OCH)
txt(mx + .35, 1.185, 'three models', c=PLU)
# residual bank
E = D['bank']
b0, b1 = .195, .925
ax.imshow(E, cmap=DIVE, extent=[mx + .04, mx + .62, b0, b1], aspect='auto', zorder=4, interpolation='nearest', vmin=-2.4, vmax=2.4)
ax.add_patch(Rectangle((mx + .04, b0), .58, b1 - b0, fc='none', ec=PLUM, lw=.6, zorder=5))
yp = .60
for r_ in (3, 9, 14):
    y = b1 - (r_ + .5) * (b1 - b0) / len(E)
    ax.add_patch(Rectangle((mx + .04, y - .5 * (b1 - b0) / len(E)), .58, (b1 - b0) / len(E), fc='none', ec=INK, lw=.9, zorder=6))
    wire((mx + .62, y), (mx + .86, yp), INK, .6, .8, z=5)
txt(mx + .38, y3, 'forecast errors', c=PLU)
txt(mx + .40, y4, 'weeks by traits', c=PLU)
ax.add_patch(Circle((mx + .94, yp), .082, fc='white', ec=INK, lw=.9, zorder=7))
txt(mx + .94, yp - .003, '+', 9.4, INK, w='medium')
wire((mx + .91, 1.39), (mx + .94, yp + .08), NAVY, 1.1, 1, d='v')
head(mx + .94, yp + .085, NAVY, 'd', .05)
wire((mx + 1.0, 1.86), (mx + .97, yp + .08), NAVY, 1.1, 1, d='v', bend=.3)
# both streams enter the same model
wire((2.97, .30), (mx - .10, 1.475), BLUE, 1.3, 1, bend=.30, z=6)
head(mx - .07, 1.475, BLUE, 'r')
wire((2.99, 1.80), (mx - .10, 1.80), BRICK, 1.5, 1, z=6)
head(mx - .07, 1.80, BRICK, 'r')

# ---- 4 simulated later weeks ------------------------------------------------------------------------------------------------------------------
T_ = np.array([0, .16, .34, .52])


def fan(x, y, h, c, seed, n=26):
    r = np.random.default_rng(seed)
    P = r.normal(0, 1, (n, 4)).cumsum(1) * np.array([0, .11, .15, .19]) * h + np.outer(np.ones(n), np.array([0, -.03, -.08, -.07])) * h
    P = np.tanh(P / (h * .42)) * h * .42
    for p in P:
        ax.plot(x + T_, y + p, color=c, lw=.45, alpha=.35, zorder=4)
        ax.scatter(x + T_[1:], y + p[1:], s=1.6, color=c, alpha=.6, lw=0, zorder=5)
    ax.plot(x + T_, y + P.mean(0), color=shade(c, .15), lw=1.3, zorder=6)
    ax.scatter([x], [y], s=15, fc=c, ec='white', lw=.4, zorder=7)


fx = 4.55
fan(fx, 1.80, .82, BRICK, 1)
for i, (yy, c) in enumerate(((.815, BLUE), (.565, TEAL), (.315, PLUM))):
    fan(fx, yy, .27, c, 5 + i, 16)
txt(fx - .05, y1, 'this building', c=RED, ha='left')
txt(fx + .24, y3, 'others', c=BLU)
for y in (y2, y4):
    ax.plot([fx, fx + .52], [y + .08] * 2, color=GREY, lw=.6, zorder=4)
    for t in T_[1:]:
        ax.plot([fx + t] * 2, [y + .062, y + .098], color=GREY, lw=.6, zorder=4)
    txt(fx + .26, y - .012, 'weeks $\\ell$', c=GRY)
flow((mx + 1.02, yp + .02), (fx - .05, 1.76), BRICK, 1.4, .45)
flow((mx + 1.02, yp - .03), (fx - .05, .565), BLUE, 1.4, .45)
# truth tables
tx, tw = 5.19, .53
r = np.random.default_rng(8)
A = r.random((15, 11)) < np.linspace(.98, .55, 11)[None] * np.where(r.random((15, 1)) < .2, .6, 1)
B_ = r.random((17, 11)) < np.linspace(.55, .22, 11)[None]
for Mx, ya, h, c in ((A, 1.43, .73, BRICK), (B_, .195, .73, BLUE)):
    ax.imshow(Mx, cmap=ListedColormap(['white', tint(c, .38)]), extent=[tx, tx + tw, ya, ya + h], aspect='auto', zorder=4, interpolation='nearest')
    for k in range(12):
        ax.plot([tx + tw * k / 11] * 2, [ya, ya + h], color='white', lw=.5, zorder=5)
    for k in range(len(Mx) + 1):
        ax.plot([tx, tx + tw], [ya + h * k / len(Mx)] * 2, color='white', lw=.4, zorder=5)
    ax.add_patch(Rectangle((tx, ya), tw, h, fc='none', ec=c, lw=.7, zorder=6))
for y, c in ((y1, RED), (y3, BLU)):
    txt(tx + tw / 2 + .005, y, 'true later', c=c)
for y in (y2, y4):
    txt(tx + tw / 2, y, 'sentences', c=GRY)
flow((fx + .54, 1.79), (tx - .015, 1.79), BRICK, 1.2)
flow((fx + .54, .56), (tx - .015, .56), BLUE, 1.2)

# ---- 5 choice of the set -----------------------------------------------------------------------------------------------------------------
hx, hy, hb = 5.98, 1.865, .081
a = np.array([.10, .24, .30, .22, .10, .04])
b = np.array([0, .02, .07, .17, .32, .42])
for k in range(6):
    ax.add_patch(Rectangle((hx + k * hb * 2.12, hy), hb * .92, a[k] * .69, fc=tint(BLUE, .5), ec=BLUE, lw=.6, zorder=5))
    ax.add_patch(Rectangle((hx + k * hb * 2.12 + hb * .95, hy), hb * .92, b[k] * .69, fc=tint(BRICK, .4), ec=BRICK, lw=.6, zorder=5))
ax.plot([hx - .02, hx + 1.05], [hy] * 2, color=INK, lw=.7, zorder=6)
txt(hx - .04, y1, '$M{-}1$ others', c=BLU, ha='left')
txt(hx + 1.09, y1, 'target', c=RED, ha='right')
txt(hx + .515, 1.785, 'true sentences each', c=GRY)
flow((tx + tw, 1.92), (hx - .035, 2.02), BRICK, 1.2)
wire((tx + tw, .62), (hx - .035, 1.93), BLUE, 1.2, 1, bend=.42, z=6)
head(hx - .035, 1.93, BLUE, 'r')
# composer lattice
lx = np.linspace(6.00, 6.985, 5)
ly = [1.395, 1.235, 1.075]
ch_ = [0, 2, 1, 1, 0]
for i in range(4):
    for p in ly:
        for q in ly:
            ax.plot([lx[i], lx[i + 1]], [p, q], color=OCHRE, lw=.35, alpha=.55, zorder=3)
    ax.plot([lx[i], lx[i + 1]], [ly[ch_[i]], ly[ch_[i + 1]]], color=shade(OCHRE, .15), lw=1.6, zorder=4)
for i in range(5):
    for k, p in enumerate(ly):
        s = ch_[i] == k
        ax.add_patch(Circle((lx[i], p), .060, fc=tint(OCHRE, .45) if s else 'white', ec=shade(OCHRE, .15), lw=1. if s else .7, zorder=6))
        if s:
            ax.add_patch(Circle((lx[i], p), .026, fc=shade(OCHRE, .15), ec='none', zorder=7))
txt(6.495, 1.525, 'search over sets', c=OCH)
txt(6.495, 1.655, 'identification rate', c=INK)
wire((7.045, 1.715), (7.045, 1.475), OCHRE, 1.1, 1, d='v', z=6)
head(7.045, 1.47, OCHRE, 'd', .045)
wire((5.945, 1.475), (5.945, 1.715), OCHRE, 1.1, 1, d='v', z=6)
head(5.945, 1.72, OCHRE, 'u', .045)
# candidates travel from the compiler to the composer along the gap between the lanes
yg = 1.183
ax.plot([gx + gw * 6.6] * 2 + [5.86], [yT, yg, yg], color=RED, lw=1.1, ls=(0, (3, 1.6)), zorder=.6)
head(5.93, yg, RED, 'r')
ax.plot([5.85, 5.89], [yg, yg], color=RED, lw=1.1, zorder=.6)
for x_, s_ in ((.09, 'the building whose report is written'), (4.485, 'candidate sentences')):
    ax.text(x_, yg, s_, fontsize=8., color=RED, ha='left', va='center', zorder=9, bbox=dict(fc='white', ec='none', pad=.6))

# ---- 6 report and later check -----------------------------------------------------------------------------------------------------------
title(5.93, .825, 6, 'Report, checked', TEAL)
box(5.94, .085, .50, .625, TEAL, 1., .7, .03, 4)
for i in range(5):
    y = .637 - .121 * i
    ax.add_patch(Rectangle((5.975, y - .031), .062, .062, fc='white', ec=TEAL, lw=.7, zorder=6))
    if i != 3:
        ax.plot([5.987, 6.001, 6.036], [y, y - .02, y + .036], color=BRICK, lw=1., zorder=7, solid_capstyle='round')
    ax.plot([6.07, 6.07 + [.31, .27, .33, .24, .30][i]], [y] * 2, color=tint(TEAL, .35), lw=2.2, zorder=6, solid_capstyle='round')
hs = [(6.535 + .138 * (i % 4), .245 - .155 * (i // 4)) for i in range(8)]
for i, (x, y) in enumerate(hs):
    t = i == 4
    c = BRICK if t else BLUE
    ax.add_patch(Polygon([(x, y), (x, y + .066), (x + .045, y + .108), (x + .09, y + .066), (x + .09, y)], closed=True, fc=tint(c, .35 if t else .8), ec=c, lw=1. if t else .5, zorder=6))
wire((6.44, .26), (hs[4][0] - .01, hs[4][1] + .04), BRICK, 1.2, 1, z=7)
head(hs[4][0] - .005, hs[4][1] + .04, BRICK, 'r', .04)
# predicted identification rate: send, or hold back
gx0, gy0, gr = 6.79, .515, .175
for a0, a1, c in ((120, 180, CORAL), (60, 120, GOLD), (0, 60, SAGE)):
    ax.add_patch(Wedge((gx0, gy0), gr, a0, a1, width=.055, fc=tint(c, .15), ec='white', lw=.6, zorder=6))
ax.plot([gx0, gx0 + .145 * np.cos(np.radians(42))], [gy0, gy0 + .145 * np.sin(np.radians(42))], color=INK, lw=1.2, zorder=7, solid_capstyle='round')
ax.add_patch(Circle((gx0, gy0), .021, fc=INK, ec='none', zorder=8))
txt(6.785, .43, 'send/hold', c=TEA)
wire((6.495, .985), (6.495, .93), TEAL, 1.4, 1, d='v', z=6)
head(6.495, .922, TEAL, 'd')

if __name__ == '__main__':
    check(f, 'fig1_method', hi=9.5)
    save(f, 'fig1_method')
