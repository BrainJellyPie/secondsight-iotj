"""Which traits the reports of SecondSight mention, for every population."""
from figkit import *
from traits import NAMES, J, LV
from names import POP
import matplotlib as mpl
from matplotlib.textpath import TextPath
D = np.load(HERE + '/experiment_data.npy', allow_pickle=True).item()
pops = D['pops']
Wc, H = 3.49, 2.95                                                                        # one column
f = plt.figure(figsize=(Wc, H), facecolor='white')
W = Wc
axes = lambda f, x, y, w, h, **k: f.add_axes([x / W, y / H, w / W, h / H], **k)
# ---- (c) trait wheel ---------------------------------------------------------------------------------------------------------------------
GROUP = [('Total use', [0], GREY), ('Workday hours', list(range(1, 9)), BLUE), ('Weekend hours', list(range(9, 17)), TEAL), ('Shape of the week', [17, 18, 19, 39, 40, 41], OCHRE), ('Peaks and floors', [20, 21, 22, 23, 31, 32, 33, 38, 42], BRICK),
         ('Timing', [24, 25, 26, 34, 35, 36, 37], PLUM), ('Rhythm', [27, 28, 29, 30], MOSS)]
q_ = 2.78 / 2.52                                                                          # inches per unit
a = axes(f, .30, .0, 2.90, 2.83)
a.set_xlim(-1.45 / q_, 1.45 / q_), a.set_ylim(-1.415 / q_, 1.415 / q_), a.axis('off')
gap, n = 1.1, sum(len(g) for _, g, _ in GROUP)
step = 360 / (n + gap * len(GROUP))
U = D['use']
vm = np.quantile(U, .985)
r0, dr = .415, .079
em = FS / 72 / q_ / 10                                                                    # one tenth of the font size in axis units


def bent(s, mid, r, c, inside):
    """text on a circle, each letter placed by its own advance width"""
    fp = fm.FontProperties(family='Inter', weight='medium')
    adv = [(TextPath((0, 0), s[:i + 1] + '.', size=10, prop=fp).get_extents().x1 - TextPath((0, 0), '.', size=10, prop=fp).get_extents().x1) for i in range(len(s))]
    x = np.r_[0, adv]
    cen = (x[:-1] + x[1:]) / 2 - x[-1] / 2
    for ch_, u in zip(s, cen * em * 1.03):
        th = np.radians(mid) + (u / r if inside else -u / r)
        a.text(r * np.cos(th), r * np.sin(th), ch_, fontsize=FS, color=dark(c), ha='center', va='center_baseline', rotation=np.degrees(th) + (90 if inside else -90), rotation_mode='anchor', fontweight='medium', gid='rim')


t = 90 + step / 2
for name, js, c in GROUP:
    t0 = t
    for j in js:
        for i in range(8):
            a.add_patch(Wedge((0, 0), r0 + dr * (i + 1), t - step, t, width=dr, fc=WARM(min(U[i, j] / vm, 1) * .92), ec='white', lw=.35))
        t -= step
    a.add_patch(Wedge((0, 0), r0 + 8 * dr + .055, t, t0, width=.033, fc=c, ec='none'))
    mid = ((t + t0) / 2) % 360
    low = 180 < mid < 360                                                                 # lower half: letters stand on the outside, read left to right
    bent(name, mid, r0 + 8 * dr + .138, c, low)
    t -= gap * step
for y, t_, c in ((.14, 'inside out:', dark(GREY)), (.0, 'populations', INK), (-.14, 'of Table I', INK)):
    a.text(0, y, t_, fontsize=FS, ha='center', va='center', color=c)
cb = axes(f, 2.86, H - .115, .30, .07)                                                      # scale of the wheel, in its empty corner
b = plt.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(0, 1), LinearSegmentedColormap.from_list('u', WARM(np.linspace(0, .92, 256)))), cax=cb, orientation='horizontal', ticks=[])
b.outline.set_visible(False)
for x_, t_, ha in ((2.83, 'share 0', 'right'), (3.19, f'{100 * vm:.0f}%', 'left')):
    f.text(x_ / W, (H - .08) / H, t_, fontsize=FS, ha=ha, va='center')

if __name__ == '__main__':
    save(f, 'figS1_traits')
