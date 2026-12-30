"""Why cautious claims identify better: theory, the claims that were chosen, and what happens when the strength is prescribed."""
from figkit import *
from names import nm
import matplotlib as mpl, matplotlib.patheffects as pe
from matplotlib.textpath import TextPath
D = np.load(HERE + '/experiment_data.npy', allow_pickle=True).item()
T, pops = D['theory'], D['pops']
H = 2.74
f = fig(H)
halo = [pe.withStroke(linewidth=1.8, foreground='white', alpha=.9)]
yu, hu, yl_, hl, tu, tl = 1.64, .85, .345, .72, H - .115, 1.185                            # upper row, lower row, their title lines

# ---- (a) identification rate of k = 5 sentences over persistence and fraction q ------------------------------------------------------------------
a = axes(f, .54, yu, 1.72, hu)
rho, qs = T['rho'], T['qs']
im = a.pcolormesh(rho, qs, T['S5'], cmap=WARM, shading='gouraud', vmin=0, vmax=1, rasterized=True)
a.set_yscale('log'), a.set_ylim(.03, .7), a.set_xlim(.4, .98)
a.set_yticks([.05, .1, .25, .5]), a.set_yticklabels(['5%', '10%', '25%', '50%']), a.minorticks_off()
a.set_xticks([.4, .6, .8]), a.set_xticklabels(['0.4', '0.6', '0.8'])
hk = {}
for k, c, ls in ((1, NAVY, '-'), (3, TEAL, '--'), (5, INK, '-'), (10, PLUM, '-.')):
    r = np.convolve(np.r_[[T[f'ridge{k}'][0]] * 3, T[f'ridge{k}'], [T[f'ridge{k}'][-1]] * 3], np.ones(7) / 7, 'valid')
    hk[k], = a.plot(rho, r, color=c, lw=1.8 if k == 5 else 1.1, ls=ls, label=f'$k$ = {k}')
    if k in (1, 10):
        a.text(.56, np.interp(.56, rho, r) * 1.25, f'$k$ = {k}', color=dark(c), fontsize=FS, ha='center', va='center', path_effects=halo)
a.legend(handles=[hk[5], hk[3]], ncol=2, loc='center left', bbox_to_anchor=(.02, .47), fontsize=FS, handlelength=1.8, columnspacing=1.)
a.set_xlabel('Persistence of the trait (correlation)'), a.set_ylabel('Fraction $q$')
cb = axes(f, 2.31, yu, .07, hu)
b = plt.colorbar(im, cax=cb, ticks=[0, .5, 1])
cb.set_yticklabels(['0', '50', '100']), cb.tick_params(length=0, pad=1.5), b.outline.set_visible(False)
cb.set_ylabel('Rate (%)', fontsize=FS, labelpad=-3)
letter(f, .03, tu, 'a', 'Best claim in theory')

# ---- (b) claims of SecondSight ---------------------------------------------------------------------------------------------------------
a = axes(f, .54, yl_, 1.72, hl)
ch = np.concatenate([D['chosen'][p] for p in pops])
o = np.array_split(np.argsort(ch[:, 0], kind='stable'), 8)                                # eight equal groups of sentences, from fleeting to lasting traits
g = np.array([[(ch[i, 1] == q).mean() for i in o] for q in range(4)])
xm = [ch[i, 0].mean() for i in o]
bot = np.zeros(8)
cq = [tint(OCHRE, .72), GOLD, CORAL, BRICK]
for q in range(4):
    a.bar(np.arange(8), g[q], width=1, bottom=bot, fc=cq[q], ec='white', lw=.9)
    a.text(7.62, bot[7] + g[q, 7] / 2 + (.055 if q == 3 else -.035 if q == 2 else 0), ['50%', '25%', '10%', '5%'][q], fontsize=FS, ha='left', va='center')
    bot += g[q]
a.set_xlim(-.5, 7.5), a.set_ylim(0, 1), a.set_yticks([0, .5, 1]), a.set_yticklabels(['0', '50', '100'])
a.set_xticks(range(8)), a.set_xticklabels([f'{v:.2f}' if i in (0, 2, 4, 7) else '' for i, v in enumerate(xm)]), a.tick_params(axis='x', length=0)
a.set_xlabel('Persistence of the trait (correlation)'), a.set_ylabel('Share (%)', labelpad=0)
letter(f, .03, tl, 'b', 'Claims of SecondSight')

# ---- (c) strongest true claim -> claim that was made ----------------------------------------------------------------------------------
a = axes(f, 3.19, yu - .10, 1.30, hu + .10)
F = D['flow'] / D['flow'].sum()
a.set_xlim(0, 1), a.set_ylim(0, 1.20), a.axis('off')
lab = ['50%', '25%', '10%', '5%']
gp = .065
yl, yr = {}, {}
y = 0
for q in range(4):
    yl[q] = y
    y += F[q].sum() + gp
y = 0
for q in range(4):
    yr[q] = y
    y += F[:, q].sum() + gp
cl, cr = dict(yl), dict(yr)
for t_ in range(4):
    for q in range(4):
        v = F[t_, q]
        if v > 0:
            p = Path([(.06, cl[t_]), (.5, cl[t_]), (.5, cr[q]), (.94, cr[q]), (.94, cr[q] + v), (.5, cr[q] + v), (.5, cl[t_] + v), (.06, cl[t_] + v), (.06, cl[t_])], [1, 4, 4, 4, 2, 4, 4, 4, 79])
            a.add_patch(PathPatch(p, fc=tint(cq[t_], .25), ec='white', lw=.3, alpha=.8))
            cl[t_] += v
            cr[q] += v
for q in range(4):
    for x, yy, v, ha in ((0, yl[q], F[q].sum(), 'right'), (.94, yr[q], F[:, q].sum(), 'left')):
        a.add_patch(Rectangle((x, yy), .06, v, fc=cq[q], ec=shade(cq[q], .2), lw=.5))
        a.text(-.03 if ha == 'right' else 1.03, yy + v / 2 + (.03 if q == 3 and ha == 'left' else -.012 if q == 2 and ha == 'left' else 0), lab[q], fontsize=FS, ha=ha, va='center')
f.text(2.90 / W, (yu - .19) / H, 'strongest true claim', fontsize=FS, ha='left', va='center', color=dark(GREY)), f.text(4.84 / W, (yu - .19) / H, 'chosen claim', fontsize=FS, ha='right', va='center', color=dark(GREY))
letter(f, 2.78, tu, 'c', 'From strong to cautious')

# ---- (d) prescribed strength ----------------------------------------------------------------------------------------------------------
a = axes(f, 3.74, yl_, 1.06, hl)
R = D['strongest']
for i, (k, t, c) in enumerate((('half', 'only halves', OCHRE), ('strongest', 'only strongest', NAVY), ('free', 'free choice', BRICK))):
    v = 100 * np.array([R[k][p] for p in pops])
    a.barh(i, v.mean(), height=.66, fc=tint(c, .55), ec=c, lw=.7, zorder=2)
    a.scatter(v, np.full(8, i) + np.linspace(-.2, .2, 8), s=5, color=shade(c, .15), lw=0, zorder=4)
    a.text(1.2, i - .05, f'{v.mean():.1f}', fontsize=FS, va='center', ha='left', zorder=6, color=shade(c, .45))
a.set_yticks(range(3)), a.set_yticklabels(['Only halves', 'Only strongest', 'Free choice']), a.tick_params(axis='y', length=0)
a.set_xlim(0, 68), a.set_xticks([0, 20, 40, 60]), a.set_ylim(-.5, 2.5)
a.set_xlabel('Identification rate (%)')
letter(f, 2.78, tl, 'd', 'Restricted claims')

# ---- (e) number of sentences ----------------------------------------------------------------------------------------------------------
a = axes(f, 5.46, yl_, 1.64, yu + hu - yl_)
G = D['length']
K = [1, 2, 3, 5, 7, 10]
sty = (('SecondSight', BRICK, '-', '*'), *([('Querier network', NAVY, '-', 'o')] if ('Querier network', 10) in G['denmark'] and ('Querier network', 10) in G['uci'] else []), ('SHAP', PLUM, '--', '^'), ('Anchors', MOSS, '--', 'P'), ('Track record', TEAL, '-', 's'), ('Utility letter', OCHRE, '-.', 'D'))
E = {}
for m, c, ls, mk in sty:
    E[m] = [100 * np.mean([G[p][m, k] for p in G]) for k in K]
    a.plot(K, E[m], color=c, ls=ls, marker=mk, ms=7 if mk == '*' else 3.4, lw=1.6 if mk == '*' else 1.1, mec='white', mew=.4, label=nm(m))
a.set_xlim(.6, 10.4), a.set_xticks([1, 3, 5, 7, 10]), a.set_ylim(0, 84), a.set_yticks([0, 20, 40, 60])
a.legend(loc='upper left', bbox_to_anchor=(.03, 1.02), ncol=1, handlelength=1.9, labelspacing=.1, borderaxespad=0)
a.set_xlabel('Sentences in the report'), a.set_ylabel('Identification rate (%)', labelpad=1)
letter(f, 5.04, tu, 'e', 'Number of sentences')
if __name__ == '__main__':
    check(f, 'fig4_claims')
    save(f, 'fig4_claims')
