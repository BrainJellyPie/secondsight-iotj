"""Looking ahead and selecting jointly; other scoring rules, other buildings and imperfect data; larger groups, lost readings, small reference groups and short histories."""
from figkit import *
from names import nm
import matplotlib.patheffects as pe
D = np.load(HERE + '/experiment_data.npy', allow_pickle=True).item()
pops, order = D['pops'], D['order']
H = 3.02
f = fig(H)
ST = {'SecondSight': (BRICK, '-', '*', 6.8), 'Querier network': (NAVY, '-', 'o', 3.4), 'SHAP': (PLUM, '--', '^', 3.5), 'Track record': (TEAL, '-', 's', 3.1), 'Anchors': (MOSS, '--', 'P', 3.8), 'Utility letter': (OCHRE, '-.', 'D', 3.0)}


def line(a, x, y, m):
    c, ls, mk, ms = ST[m]
    a.plot(x, y, color=c, ls=ls, marker=mk, ms=ms, lw=1.6 if m == 'SecondSight' else 1.1, mec='white', mew=.4, zorder=6 if m == 'SecondSight' else 4)


hd = [plt.Line2D([], [], color=ST[m][0], ls=ST[m][1], marker=ST[m][2], ms=ST[m][3] if m == 'SecondSight' else 3.6, lw=1.3, mec='white', mew=.4, label=nm(m)) for m in ST]
f.legend(handles=hd, loc='upper right', bbox_to_anchor=(.998, 1.0), ncol=6, handlelength=1.6, columnspacing=.95, borderaxespad=.12, fontsize=FS, handletextpad=.4)

# (a) assumptions about the later weeks x selection
a = axes(f, .70, .345, 1.32, 2.20)
EV = [('current', 'Like the\nweek of\nwriting'), ('past', 'Like the\nknown\nweeks'), ('similar', 'Like\nsimilar\nhistories'), ('forecast', 'Forecast\nmodel')]
for i, (k, t) in enumerate(EV):
    y = 3 - i
    for d, s, c in ((.21, 'single', NAVY), (-.21, 'joint', BRICK)):
        v = 100 * np.array([D['evidence'][k, s][p] for p in pops])
        a.barh(y + d, v.mean(), height=.38, fc=tint(c, .60 if s == 'joint' else .72), ec=c, lw=.8, zorder=2)
        a.scatter(v, np.full(8, y + d) + np.linspace(-.12, .12, 8), s=5, color=c, alpha=.8, lw=0, zorder=4)
        a.text(1.2, y + d - .02, f'{v.mean():.1f}', fontsize=FS, va='center', ha='left', zorder=6, color=shade(c, .4), path_effects=[pe.withStroke(linewidth=1.6, foreground=tint(c, .60 if s == 'joint' else .72))])
a.set_yticks(range(4)), a.set_yticklabels([t for _, t in EV[::-1]], linespacing=.95), a.tick_params(axis='y', length=0)
a.set_xlim(0, 66), a.set_xticks([0, 20, 40, 60]), a.set_ylim(-.5, 3.5), a.set_xlabel('Identification rate (%)')
a.text(65, 3.21, 'individually', fontsize=FS, color=dark(NAVY), ha='right', va='center', fontweight='medium'), a.text(65, 2.79, 'jointly', fontsize=FS, color=dark(BRICK), ha='right', va='center', fontweight='medium')
letter(f, .03, H - .37, 'a', 'Look ahead and selection')

# (b) other conditions
a = axes(f, 3.36, .345, 1.27, 2.20)
mean = lambda g: {m: 100 * np.mean([g(m, p) for p in pops]) for m in order}
G5 = list(D['similar'].values()) + list(D['site'].values())
rows = [('Main test', mean(lambda m, p: D['rules'][m][p][0])),
        ('Rarity weights', mean(lambda m, p: D['rules'][m][p][1])), ('Likelihood weights', mean(lambda m, p: D['rules'][m][p][2])), ('All five true', mean(lambda m, p: D['rules'][m][p][3])), ('At least four true', mean(lambda m, p: D['rules'][m][p][4])),
        ('Same kind or site', {m: 100 * np.mean([x['rate'][m] for x in G5]) for m in order}), ('Most similar', mean(lambda m, p: D['look'][m][p])),
        ('Half of data lost', mean(lambda m, p: D['lost'][.5][m][p])), ('Defects in all weeks', {m: 100 * np.mean([x['rate'][m] for x in D['defect'].values()]) for m in order} if len(D['defect']) == 8 else None)]
rows = [r for r in rows if r[1]]
yy = {'Main test': 9.5, 'Rarity weights': 8.2, 'Likelihood weights': 7.2, 'All five true': 6.2, 'At least four true': 5.2, 'Same kind or site': 3.9, 'Most similar': 2.9, 'Half of data lost': 1.6, 'Defects in all weeks': .6}
for t, v in rows:
    y = yy[t]
    a.plot([max(v[m] for m in order[1:]), v['SecondSight']], [y, y], color=tint(BRICK, .6), lw=3, solid_capstyle='butt', zorder=2)
    for m in order:
        if m not in ST:
            a.scatter(v[m], y, s=7, color=tint(GREY, .45), lw=0, zorder=3)
    for m in list(ST)[1:]:
        c, _, mk, ms = ST[m]
        a.scatter(v[m], y, s=ms ** 2 * 1.15, marker=mk, color=c, ec='white', lw=.35, zorder=5)
    a.scatter(v['SecondSight'], y, s=52, marker='*', color=BRICK, ec='white', lw=.4, zorder=7)
for y in (8.85, 4.55, 2.25):
    a.axhline(y, color=SILVER, lw=.6, zorder=1)
a.set_yticks([yy[t] for t, _ in rows]), a.set_yticklabels([t for t, _ in rows]), a.tick_params(axis='y', length=0)
a.set_xlim(0, 48), a.set_xticks([0, 20, 40]), a.set_ylim(0, 10.1), a.grid(axis='x', color='#DDE1E8', lw=.6), a.set_xlabel('Identification rate (%)')
letter(f, 2.20, H - .37, 'b', 'Other rules, buildings, data')

xu, xv, w, h, yu, yl = 4.99, 6.21, .80, .80, 1.745, .345
# (c) number of buildings
a = axes(f, xu, yu, w, h)
big = [i for i, p in enumerate(pops) if p in ('bdg_electricity', 'london', 'swiss', 'spain', 'denmark')]
SZ = list(D['sizes'])
for m in ST:
    line(a, SZ, 100 * np.mean([D['size'][m][i] for i in big], 0), m)
a.plot(SZ, 100 / np.array(SZ), color=GREY, lw=.8, ls=(0, (1, 1.4)))
a.set_xscale('log'), a.set_xticks([2, 10, 50, 400]), a.set_xticklabels(['2', '10', '50', '400']), a.minorticks_off()
a.set_ylim(0, 100), a.set_yticks([0, 50, 100]), a.set_xlabel('Buildings')
letter(f, 4.76, H - .37, 'c', 'Larger groups')
# (d) lost readings
a = axes(f, xv, yu, w, h)
for m in ST:
    line(a, [0, 10, 30, 50], [100 * np.mean(D['pick'][m])] + [100 * np.mean([D['lost'][q][m][p] for p in pops]) for q in (.1, .3, .5)], m)
a.set_ylim(0, 48), a.set_yticks([0, 20, 40]), a.set_xticks([0, 30, 50]), a.set_xlabel('Lost readings (%)')
letter(f, 5.96, H - .37, 'd', 'Lost data')
# (e) reference buildings, (f) past weeks
for x, key, K, t, s, x0 in ((xu, 'library', (25, 50, 100, 200, 400), 'Small systems', 'e', 4.76), (xv, 'history', (0, 1, 2, 4, 8, 16), 'New customers', 'f', 5.96)):
    a = axes(f, x, yl, w, h)
    G = D[key]
    for m in ('SecondSight', 'SHAP', 'Track record', 'Anchors'):
        line(a, range(len(K)), [100 * np.mean([G[p][m, k] for p in G]) for k in K], m)
    a.set_xticks(range(len(K))), a.set_xticklabels(['25', '', '100', '', '400'] if key == 'library' else [str(k) for k in K]), a.set_ylim(0, 48), a.set_yticks([0, 20, 40]), a.set_xlim(-.3, len(K) - .7)
    a.set_xlabel('Reference buildings' if key == 'library' else 'Past weeks known')
    letter(f, x0, 1.235, s, t)
if __name__ == '__main__':
    check(f, 'fig5_conditions')
    save(f, 'fig5_conditions')
