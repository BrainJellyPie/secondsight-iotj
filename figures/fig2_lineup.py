"""Reports on 50 homes: how many sentences of each report are true for each home four weeks later."""
from figkit import *
from names import nm
N = np.load(HERE + '/lineup.npy', allow_pickle=True).item()
H = 1.60
f = fig(H)
C = N['C']
M = C['SecondSight']
T4 = ['Weekly change', 'Utility letter', 'Querier network', 'SecondSight']
o = np.argsort([-(M[i, i] - np.sort(np.delete(M[i], i))[-1]) for i in range(50)], kind='stable')
z, x0, y0, st = 1.215, .185, .17, 1.345
for k, m in enumerate(T4):
    a = axes(f, x0 + st * k, y0, z, z)
    im = a.imshow(C[m][np.ix_(o, o)], cmap=WARM, vmin=0, vmax=5, interpolation='nearest')
    a.set_xticks([]), a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(True), s.set_color('#C9B79A'), s.set_linewidth(.5)
    letter(f, x0 + st * k - (.15 if k == 0 else .02), y0 + z + .05, 'abcd'[k], nm(m), dx=.115)
f.text(.085 / W, (y0 + z / 2) / H, 'Report on home', fontsize=FS, ha='center', va='center', rotation=90)
f.text((x0 + (3 * st + z) / 2) / W, .08 / H, 'Home whose data are read four weeks later, in the same order', fontsize=FL, ha='center', va='center')
xr = x0 + 3 * st + z
c = axes(f, xr + .06, y0, .07, z)
b = plt.colorbar(im, cax=c, ticks=range(6))
c.tick_params(length=0, pad=1.5), b.outline.set_visible(False)
c.set_ylabel('True sentences', fontsize=FS, labelpad=1)
a = axes(f, 5.95, y0, .42, z)
y = np.arange(4)[::-1]
for k, m in enumerate(T4):
    dg = np.diag(C[m])
    nn = np.array([1 / (C[m][i] == dg[i]).sum() if dg[i] == C[m][i].max() else 0 for i in range(50)]).mean()
    col = [GREY, OCHRE, NAVY, BRICK][k]
    a.barh(y[k], nn, height=.66, fc=tint(col, .35), ec=col, lw=.8)
    a.text(nn + .03, y[k], f'{100 * nn:.1f}', fontsize=FS, va='center', color=INK)
a.set_yticks(y), a.set_yticklabels(['a', 'b', 'c', 'd'])
a.set_xlim(0, .92), a.set_xticks([]), a.spines['bottom'].set_visible(False), a.set_ylim(-.5, 3.5)
a.tick_params(axis='y', length=0)
letter(f, 5.77, y0 + z + .05, 'e', 'Identified')
f.text(6.12 / W, .08 / H, 'Rate (%)', fontsize=FL, ha='center', va='center')
a = axes(f, 6.52, y0 + .12, .60, z - .22)
dg, q = np.diag(M), M[~np.eye(50, dtype=bool)]
x = np.arange(6)
hs_, ht_ = [(q == v).mean() for v in x], [(dg == v).mean() for v in x]
a.bar(x - .21, hs_, .42, fc=tint(BLUE, .45), ec=BLUE, lw=.6), a.bar(x + .21, ht_, .42, fc=tint(BRICK, .35), ec=BRICK, lw=.6, hatch='////')
a.text(-.45, max(ht_) * 1.48, 'target', fontsize=FS, color=dark(BRICK), va='center', fontweight='medium'), a.text(-.45, max(ht_) * 1.27, 'others', fontsize=FS, color=dark(BLUE), va='center', fontweight='medium')
i, k = int(np.argmax(hs_)), int(np.argmax(ht_))                                           # share of the most frequent count of each group
a.text(i - .21, hs_[i] + .012, f'{100 * hs_[i]:.0f}%', fontsize=FS, color=dark(BLUE), ha='center', va='bottom'), a.text(5.55, ht_[k] + .012, f'{100 * ht_[k]:.0f}%', fontsize=FS, color=dark(BRICK), ha='right', va='bottom')
a.set_ylim(0, max(ht_) * 1.56)
print('others', np.round(hs_, 3), 'target', np.round(ht_, 3))
a.set_xticks(x), a.set_yticks([]), a.spines['left'].set_visible(False), a.set_xlim(-.55, 5.55), a.tick_params(axis='x', length=0)
f.text(6.80 / W, .08 / H, 'True in (d)', fontsize=FL, ha='center', va='center')
letter(f, 6.58, y0 + z + .05, 'f', 'Count', dx=.09)
if __name__ == '__main__':
    check(f, 'fig2_lineup')
    save(f, 'fig2_lineup')
