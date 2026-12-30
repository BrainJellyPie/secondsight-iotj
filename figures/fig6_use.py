"""What the reports are good for: tariffs, a rate that is known in advance, and a rate that can be limited."""
from figkit import *
from names import nm
import matplotlib.patheffects as pe
D = np.load(HERE + '/experiment_data.npy', allow_pickle=True).item()
pops, order = D['pops'], D['order']
H = 2.86
f = fig(H)
yu, hu, yl, hl, tu, tl = 1.83, .86, .345, .86, H - .115, 1.275
halo = [pe.withStroke(linewidth=1.6, foreground='white')]

# (a) identification rate against saving, mean of the populations
a = axes(f, .42, yu, 2.72, hu)
X = {m: (100 * np.mean(D['pick'][m]), 100 * np.mean(D['saving'][m])) for m in order}
for m in order:
    k, u = m == 'SecondSight', m in ('Weekly change', 'Utility letter')
    a.scatter(*X[m], s=66 if k else 20, marker='*' if k else ('D' if u else 'o'), color=BRICK if k else (GOLD if u else tint(NAVY, .30)), ec='white' if k else INK, lw=.5 if k else .55, zorder=8 if k else 6)
for m, dx, dy, ha in (('SecondSight', -.2, -9.5, 'center'), ('Weekly change', 1.1, 0, 'left'), ('Utility letter', 1.0, -3., 'left'), ('Random facts', -.2, 8.5, 'center'), ('Querier network', 0, 9., 'center')):
    a.text(X[m][0] + dx, X[m][1] + dy, nm(m), fontsize=FS, ha=ha, va='center', color=dark(BRICK) if m == 'SecondSight' else INK, fontweight='medium' if m == 'SecondSight' else 'normal', path_effects=halo, zorder=9)
a.set_xlim(0, 48), a.set_ylim(15, 92), a.set_xticks([0, 10, 20, 30, 40]), a.set_yticks([20, 40, 60, 80])
a.set_xlabel('Identification rate (%)'), a.set_ylabel('Saving (%)', labelpad=1)
letter(f, .03, tu, 'a', 'Identification and saving')

# (b) saving by method
a = axes(f, 4.70, yu, 2.40, hu)
ms = [m for m in order if m in ('SecondSight', 'Querier network', 'Speaker network', 'SHAP', 'Track record', 'Anchors', 'Utility letter')]
ms = sorted(ms, key=lambda m: -np.mean(D['saving'][m]))
own = 100 * np.mean(D['own'][1])
for i, m in enumerate(ms[::-1]):
    v = 100 * np.array(D['saving'][m])
    c = BRICK if m == 'SecondSight' else (OCHRE if m == 'Utility letter' else NAVY)
    a.barh(i, v.mean(), height=.80, fc=tint(c, .55), ec=c, lw=.7, zorder=2)
    a.scatter(v, np.full(8, i) + np.linspace(-.2, .2, 8), s=5, color=shade(c, .15), lw=0, zorder=4)
    a.text(1.4, i - .06, f'{v.mean():.1f}', fontsize=FS, va='center', ha='left', zorder=6, color=shade(c, .45))
a.axvline(own, color=INK, lw=.9, ls=(0, (3, 1.5)), zorder=5)
a.text(own + 2.2, 2.6, 'readings of\npast month', fontsize=FS, ha='left', va='center', linespacing=.95)
a.set_yticks(range(len(ms))), a.set_yticklabels([nm(m) for m in ms[::-1]])
a.tick_params(axis='y', length=0), a.set_xlim(0, 118), a.set_xticks([0, 25, 50, 75, 100]), a.set_ylim(-.55, len(ms) - .45)
a.set_xlabel('Saving (%)')
letter(f, 3.36, tu, 'b', 'Tariff selection')

# (c) predicted and actual rate
a = axes(f, .42, yl, 1.62, hl)
for p in pops:
    q, r = 100 * D['cal'][p]['raw'], 100 * D['cal'][p]['real']
    o = np.array_split(np.argsort(q), 5)
    a.scatter([q[i].mean() for i in o], [r[i].mean() for i in o], s=9, color=tint(NAVY, .45), lw=0, zorder=3)
A = 100 * np.concatenate([D['cal'][p]['raw'] for p in pops]), 100 * np.concatenate([D['cal'][p]['real'] for p in pops])
o = np.array_split(np.argsort(A[0]), 10)
a.plot([0, 100], [0, 100], color=GREY, lw=.7, ls=(0, (3, 1.5)))
a.plot([A[0][i].mean() for i in o], [A[1][i].mean() for i in o], color=BRICK, lw=1.6, marker='o', ms=3.8, mec='white', mew=.4, zorder=6)
a.set_xlim(0, 100), a.set_ylim(0, 100), a.set_xticks([0, 50, 100]), a.set_yticks([0, 50, 100])
a.set_xlabel('Predicted rate (%)'), a.set_ylabel('Actual rate (%)', labelpad=0)
letter(f, .03, tl, 'c', 'Predicted and actual rate')

# (d) selective sending
a = axes(f, 2.62, yl, 1.72, hl)
fr = np.linspace(.05, 1, 40)
Y = []
for p in pops:
    q, r = D['cal'][p]['raw'], D['cal'][p]['real']
    s = 100 * r[np.argsort(-q, kind='stable')]
    Y.append([s[:max(1, int(c * len(s)))].mean() for c in fr])
    a.plot(100 * fr, Y[-1], color=tint(NAVY, .45), lw=.8, zorder=3)
a.plot(100 * fr, np.mean(Y, 0), color=BRICK, lw=1.9, zorder=6)
a.text(97, np.mean(Y, 0)[-1] - 30, 'mean', fontsize=FS, color=dark(BRICK), ha='right', va='center', path_effects=halo)
a.plot([90, 90], [np.mean(Y, 0)[-1] - 23, np.mean(Y, 0)[-4] - 2], color=dark(BRICK), lw=.7, zorder=7)
a.set_ylim(0, 100), a.set_yticks([0, 50, 100]), a.set_xlim(3, 102), a.set_xticks([10, 50, 100])
a.set_xlabel('Reports sent, best predicted first (%)'), a.set_ylabel('Actual rate (%)', labelpad=0)
letter(f, 2.24, tl, 'd', 'Selective sending')

# (e) limited identification
a = axes(f, 4.94, yl, 2.16, hl)
C = [.02, .05, .1, .2, .3, .5, 1.]
x = np.arange(len(C))
q = 100 * np.array([[D['capsave'][p][c] for c in C] for p in D['capsave']]).mean(0)
a.plot(x[:-1], [100 * c for c in C[:-1]], color=GREY, lw=.8, ls=(0, (3, 1.5)), zorder=3)
a.plot(x, q[:, 0], color=TEAL, lw=1.4, marker='s', ms=3.6, mec='white', mew=.4, zorder=5)
a.plot(x, q[:, 1], color=BRICK, lw=1.6, marker='*', ms=6.5, mec='white', mew=.4, zorder=6)
a.set_xticks(x), a.set_xticklabels(['2', '5', '10', '20', '30', '50', 'none']), a.set_ylim(0, 100), a.set_yticks([0, 50, 100])
a.text(0, 58, 'saving', fontsize=FS, color=dark(TEAL), va='center'), a.text(5.05, 48, 'cap', fontsize=FS, color=dark(GREY), va='center', ha='left')
a.text(6.1, 11, 'identification rate', fontsize=FS, color=dark(BRICK), va='center', ha='right')
a.set_xlabel('Cap on the predicted rate (%)'), a.set_ylabel('Share (%)', labelpad=0)
letter(f, 4.52, tl, 'e', 'Limited identification')
if __name__ == '__main__':
    check(f, 'fig6_use')
    save(f, 'fig6_use')
