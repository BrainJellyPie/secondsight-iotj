"""Main comparison: every method on every population, the two properties of a sentence, redundancy, and the decay over the weeks."""
from figkit import *
from names import nm, POP
import matplotlib.patheffects as pe
D = np.load(HERE + '/experiment_data.npy', allow_pickle=True).item()
pops, order = D['pops'], D['order']
H = 3.04
f = fig(H)
halo = [pe.withStroke(linewidth=1.8, foreground='white', alpha=.92)]

# (a) table as a picture
n = len(order)
x0, w, y0, h = 1.36, 2.42, .03, 2.43
a = axes(f, x0, y0, w, h)
V = 100 * np.array([D['pick'][m] + [np.mean(D['pick'][m])] for m in order])
a.imshow(V, cmap=WARM, aspect='auto', vmin=0, vmax=82, interpolation='nearest')
for i in range(n):
    for j in range(9):
        a.text(j, i + .04, f'{V[i, j]:.1f}', ha='center', va='center', fontsize=FS, color=on(WARM(V[i, j] / 82)[:3]))
for k in range(10):
    a.axvline(k - .5, color='white', lw=2.2 if k in (4, 8) else .7)
for k in range(n + 1):
    a.axhline(k - .5, color='white', lw=2.2 if k == 1 else .7)
a.set_yticks(range(n)), a.set_yticklabels([nm(m) for m in order])
a.get_yticklabels()[0].set_color(BRICK)
a.set_xticks([]), a.tick_params(length=0, pad=2)
for j, t in enumerate([POP[p] for p in pops] + ['Mean']):
    a.text(j - .12, -.62, t, rotation=48, ha='left', va='bottom', fontsize=FS, rotation_mode='anchor')
for s in a.spines.values():
    s.set_visible(False)
letter(f, .03, H - .125, 'a', 'Identification rate (%)')

# (b) two properties of a sentence
bx, by, bw, bh = 4.36, 1.88, 1.33, .97
b = axes(f, bx, by, bw, bh)
AX = {m: (100 * np.mean([v[3] for v in D['all'][m]]), 100 * np.mean([v[2] for v in D['all'][m]])) for m in order}
b.fill_between([0, 100], [0, 100], -1, fc=BLUSH, ec='none')
b.plot([0, 100], [0, 100], color=BRICK, lw=1.3, zorder=3)


def dots(a, X):
    for m in order:
        k, u = m == 'SecondSight', m in ('Weekly change', 'Utility letter')
        a.scatter(*X[m], s=62 if k else 17, marker='*' if k else ('D' if u else 'o'), color=BRICK if k else (GOLD if u else tint(NAVY, .35)), ec='white' if k else INK, lw=.5 if k else .55, zorder=8 if k else (7.5 if u else 7))


dots(b, AX)
b.set_xlim(5, 65), b.set_ylim(15, 100)
b.set_xticks([10, 30, 50]), b.set_yticks([20, 60, 100])
b.set_xlabel('True for others (%)'), b.set_ylabel('Still true (%)', labelpad=0)
b.text(64, 20, 'horoscope line', color=dark(BRICK), fontsize=FS, ha='right', va='center', fontweight='medium', zorder=9)
b.text(AX['SecondSight'][0] + 1, AX['SecondSight'][1] + 9.5, 'SecondSight', fontsize=FS, ha='center', va='center', color=dark(BRICK), fontweight='medium', zorder=9, path_effects=halo)
b.text(42.5, 34.5, 'Weekly\nchanges', fontsize=FS, ha='left', va='center', zorder=9, linespacing=.92)
b.text(6.2, 41, 'Self-retrieval', fontsize=FS, ha='left', va='center', zorder=9, path_effects=halo)
b.text(43.5, 74, 'Selection', fontsize=FS, ha='left', va='center', zorder=9)
b.plot([AX['Speaker network'][0] + 1.3, 43.], [AX['Speaker network'][1] - .8, 76], color=INK, lw=.6, zorder=6)
letter(f, 3.96, H - .125, 'b', 'Single sentences')

# (c) what the sentences lose because they depend on each other
cx = 6.12
c = axes(f, cx, by, .98, bh)
R = {m: (100 * np.mean([v[1] for v in D['indep'][m]]), 100 * np.mean([v[0] for v in D['indep'][m]])) for m in order}
c.plot([0, 60], [0, 60], color=GREY, lw=.9, ls=(0, (3, 1.5)), zorder=2)
for m in order:
    x, y = R[m]
    c.plot([x, x], [y, x], color=tint(BRICK if m == 'SecondSight' else NAVY, .55), lw=1.1 if m != 'SecondSight' else 1.6, zorder=4)
dots(c, R)
c.set_xlim(0, 56), c.set_ylim(0, 56), c.set_xticks([0, 20, 40]), c.set_yticks([0, 20, 40])
c.set_xlabel('If independent (%)'), c.set_ylabel('Actual (%)', labelpad=0)
c.text(R['SecondSight'][0] - 2.5, R['SecondSight'][1] + 5.5, 'SecondSight', fontsize=FS, ha='right', va='center', color=dark(BRICK), fontweight='medium', path_effects=halo, zorder=9)
c.text(27.5, 38.5, 'loss', fontsize=FS, ha='center', va='center', color=dark(NAVY), linespacing=.95)
q = R['Querier network']
c.text(55.5, 11.5, 'Sequential', fontsize=FS, ha='right', va='center', path_effects=halo, zorder=9)
c.plot([q[0] - .3, 43.5], [q[1] - 1.7, 15.2], color=INK, lw=.6, zorder=6)
letter(f, 5.78, H - .125, 'c', 'Sets of sentences', dx=.10)

# (d) decay
d = axes(f, bx, .345, 1.40, .90)
x = np.arange(4)
show = [('SecondSight', BRICK, '-', '*', 6.5), ('Querier network', NAVY, '-', 'o', 3.4), ('SHAP', PLUM, '--', '^', 3.4), ('Track record', TEAL, '--', 's', 3.1), ('Utility letter', OCHRE, '-.', 'D', 3), ('Weekly change', GREY, ':', 'v', 3.4)]
for m, c_, ls, mk, ms in show:
    d.plot(x, 100 * np.array(D['lag'][m]).mean(0), color=c_, ls=ls, marker=mk, ms=ms, lw=1.6 if m == 'SecondSight' else 1.1, mec='white', mew=.4, zorder=6 if m == 'SecondSight' else 5, label=nm(m))
d.axhline(2, color=GREY, lw=.6, ls=(0, (1, 1.4)))
d.set_xticks(x), d.set_xticklabels(['1', '4', '12', '26']), d.set_xlim(-.12, 3.12), d.set_ylim(0, 60)
d.set_yticks([0, 20, 40, 60]), d.set_xlabel('Weeks after the report'), d.set_ylabel('Rate (%)', labelpad=1)
d.legend(loc='center left', bbox_to_anchor=(1.0, .50), fontsize=FS, handlelength=1.7, labelspacing=.24)
letter(f, 3.96, 1.34, 'd', 'Rate over the weeks')
if __name__ == '__main__':
    check(f, 'fig3_compare')
    save(f, 'fig3_compare')
