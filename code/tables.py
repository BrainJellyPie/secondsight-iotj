"""Writes the numbers of the tables as CSV files: table_I, table_IV, and table_V of the article and table_S1, S5 to S33 of the supplementary material. Rates are in percent.
Table III is written by example.py. The other tables contain definitions.

usage: python tables.py DATA.npy OUT_DIR"""
import sys, os, csv, numpy as np
from scipy.stats import spearmanr
from names import POP, nm, trait
from traits import NAMES
D = np.load(sys.argv[1], allow_pickle=True).item()
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
P8, P3, order, A = D['pops'], ('uci', 'london', 'denmark'), D['order'], np.array
oth = [m for m in order if m != 'SecondSight']
CAPS = (.02, .05, .1, .2, .3, .5, 1.)
f1 = lambda v: f'{100 * v:.1f}'
HEAD = [POP[p] for p in P8]
best = lambda r: max((m for m in r if m in oth), key=lambda m: r[m])                      # strongest other method


def write(n, head, rows):
    with open(f'{out}/table_{n}.csv', 'w', newline='') as f:
        c = csv.writer(f)
        c.writerow(head), c.writerows(rows)


def per_population(n, get, methods=order, extra=()):
    rows = [(nm(m), [get(m, i, p) for i, p in enumerate(P8)]) for m in methods] + list(extra)
    write(n, ['Method', *HEAD, 'Mean'], [[t, *map(f1, v), f1(np.mean(v))] for t, v in rows])


mean8 = lambda f: float(np.mean([f(p) for p in P8]))
first = lambda own, others: f'{int((A(own) > A(others).max(0)).sum())} of 8'              # populations in which SecondSight has the highest rate

# ---- article -------------------------------------------------------------------------------------------------------------------------------
write('I', ['Population', 'Number', 'Weeks', 'Reports'], [[POP[p], D['size of data'][p]['buildings'], D['size of data'][p]['weeks'], D['size of data'][p]['reports']] for p in P8])
rows = []
for p in P8:
    t, x = D['tests'][p], D['splits'][p]
    d = A(x['SecondSight']) - A(x[t['best']])
    rows.append([POP[p], nm(t['best']), *map(f1, t['diff']), f1(d.min()), f1(d.max()), f"{max(t['holm'].values()):.1e}"])
write('IV', ['Population', 'Strongest other method', 'Lead', '95% interval, from', 'to', 'Range of the splits, from', 'to', 'Largest adjusted p of the 17 comparisons'], rows)
# Operations are additions, multiplications, and comparisons of single numbers.
# Traits of one week of 168 readings: mean and relative load 336; daily profile of workdays, of weekend days, and of the week 360 with 40 for the shares and ratios; daily means 168 and their spread 14;
# lowest, ninth lowest, and second highest value by selection 570; deviations, squares, and cubes 840; center, peak, trough, steepest rise and fall 192; daily profiles without their mean and scale 679 and
# the likeness of consecutive days 288; three autocorrelations 934; steps between hours with their mean, maximum, and minimum 835; entropy of the daily profile 96; two counts of hours 672
TRAITS = 336 + 360 + 40 + 168 + 14 + 570 + 840 + 192 + 679 + 288 + 934 + 835 + 96 + 672
par, target, others = D['search']['parameters'], 600, 500 * 4 * 8                         # parameters of one model, simulated weeks of the target and of 500 reference buildings
WEEK = 48 * 7 + 384                                                                       # a simulated week: error times scale plus center, conversion to a rank (counted as 5), 384 comparisons
sim = lambda buildings, weeks: buildings * 4 * 3 * 2 * par + weeks * WEEK                 # four horizons, three models, two operations for each parameter
write('V', ['Task', 'Amount', 'Operations'], [['Compute the traits', '168 readings', f'{TRAITS:.0e}'], ['Simulate the later weeks of 500 reference buildings', others, f'{sim(500, others):.0e}'],
                                               ['Simulate the later weeks of the target', target, f'{sim(1, target):.0e}'], ['Search', f"{D['search']['sets']:.0f} sets", f"{D['search']['sets'] * 2 * (target + others):.0e}"]])

# ---- supplementary material ------------------------------------------------------------------------------------------------------------------
T = D['theory']
fine = lambda k, r: 100 * np.interp(r, T['rho'], T[f'ridge{k}'])
write('S1', ['Sentences k', '0.5', '0.7', '0.8', '0.9', '0.95'], [[k, *(f'{fine(k, r):.0f}' for r in (.5, .7, .8, .9, .95))] for k in (1, 3, 5, 10)])
ST = [('As in the article', 'base'), ('50 simulated weeks of the target for each horizon', 'n 50'), ('400 simulated weeks of the target for each horizon', 'n 400'), ('2 simulated weeks of each other building', 'crowd 2'),
      ('24 simulated weeks of each other building', 'crowd 24'), ('Candidates without a minimum share of simulated weeks', 'floor 0'), ('Candidates true in more than 50% of the simulated weeks', 'floor .5'),
      ('Eight partial sets, up to four passes of exchanges', 'wide search'), ('Selection for a test with M=20', 'aim M=20'), ('Selection for a test with M=200', 'aim M=200')]
write('S5', ['Settings', 'Rate'], [[t, f1(np.mean([v[0] for q, v in D['settings'].items() if q.split('|')[2] == k]))] for t, k in ST])
write('S6', ['Method', *HEAD], [[nm(m), *(f'{x:.1f}' for x in A(v, float).reshape(8, 3).mean(1))] for m, v in D['levels_note'].items()])
per_population('S7', lambda m, i, p: D['pick'][m][i], extra=[('Report with hindsight', D['pick']['Hindsight']), ('All 48 traits', [np.mean(D['full'][p]) for p in P8])])
for n, k in (('S8', 1), ('S9', 2), ('S10', 3)):
    per_population(n, lambda m, i, p: D['all'][m][i][k])
write('S11', ['Method', '1 week', '4 weeks', '12 weeks', '26 weeks'], [[nm(m), *map(f1, A(D['lag'][m]).mean(0))] for m in order])
rows = [(nm(m), *A(D['indep'][m]).mean(0)) for m in order]
write('S12', ['Method', 'Actual', 'If independent', 'Loss'], [[t, f1(a), f1(b), f1(b - a)] for t, a, b in rows])
L = ['1 week', '4 weeks', '12 weeks', '26 weeks', 'Mean']
write('S13', ['Method', *(f'All five, {x}' for x in L), *(f'At least four, {x}' for x in L)], [[nm(m), *map(f1, D['kept'][m])] for m in order])
write('S14', ['Population', *(f'SecondSight, split {s}' for s in (1, 2, 3)), *(f'Strongest other method, split {s}' for s in (1, 2, 3))],
      [[POP[p], *map(f1, D['splits'][p]['SecondSight']), *(f1(max(D['splits'][p][m][s] for m in oth)) for s in range(3))] for p in P8])
r = {p: D['defect'][p]['rate'] for p in P8}
write('S15', ['Population', 'SecondSight', 'Strongest other method', ''], [[POP[p], f1(r[p]['SecondSight']), f1(r[p][best(r[p])]), nm(best(r[p]))] for p in P8] + [['Mean', f1(mean8(lambda p: r[p]['SecondSight'])), f1(mean8(lambda p: r[p][best(r[p])])), '']])
x = [('Sequential network', [D['splits'][p]['Querier network'][0] for p in P8]), ('More training', [D['strong']['single net'][p] for p in P8]), ('More training, three networks', [D['strong']['strong'][p] for p in P8]),
     ('SecondSight', [D['splits'][p]['SecondSight'][0] for p in P8])]
write('S16', ['Method', *HEAD, 'Mean'], [[t, *map(f1, v), f1(np.mean(v))] for t, v in x])
ab, ev = lambda k: [D['ablate'][k][p] for p in P8], lambda k: [D['evidence'][k][p] for p in P8]
NM = {'forecast': 'Forecast model', 'similar': 'Like similar histories', 'past': 'Like the known weeks', 'current': 'Like the week of writing'}
CI, CA = D['change_ci'], D['ablate_ci']
rows = [('Joint selection: Forecast model (SecondSight)', ab('Full'), None)] + [('Joint selection: ' + NM[k], ev((k, 'joint')), CI[k, 'joint']) for k in ('similar', 'past', 'current')]
rows += [('Individual selection: ' + NM[k], ev((k, 'single')), CI[k, 'single']) for k in NM] + [('Individual selection: Most likely to remain true', ev('lasting'), CI['lasting'])]
rows += [('Only strongest', [D['strongest']['strongest'][p] for p in P8], CI['strongest']), ('Only halves', [D['strongest']['half'][p] for p in P8], CI['half'])]
rows += [(t, ab(k), CA[k]) for t, k in (('Forecast without past weeks', 'No history'), ('Other buildings not simulated', 'Real strangers only'), ('Without neural correction', 'No learned correction'),
                                       ('Separate errors for each trait', 'Independent surprises'), ('Simple search', 'Greedy search'))] + [('No two sentences of similar meaning', ev('groups'), CI['groups'])]
rows = [[t, *map(f1, v), f1(np.mean(v)), *(map(f1, c) if c else ('', '', ''))] for t, v, c in rows]
q = {p: {m: D['quarter'][m][p] for m in oth} for p in P8}
rows += [['Strongest other method', *(f1(max(q[p].values())) for p in P8), f1(mean8(lambda p: max(q[p].values()))), '', '', ''], ['Random facts', *(f1(q[p]['Random facts']) for p in P8), f1(mean8(lambda p: q[p]['Random facts'])), '', '', '']]
write('S17', ['Version', *HEAD, 'Mean', 'Change', '95% interval, from', 'to'], rows)
rows = []
for i, k in enumerate(('current', 'past', 'similar', 'forecast')):
    c = [f"{D['error'][:, i].mean():.3f}"]
    for s in ('single', 'joint'):
        v = D['loss'][k, s].mean(0)
        c += [f1(v[2]), f1(v[3]), f1(v[1]), f1(v[0]), f1(v[1] - v[0])]
    rows.append([NM[k], *c])
C = ('Still true', 'True for others', 'If independent', 'Actual', 'Loss')
write('S18', ['Assumption about the later weeks', 'Error of the scores', *(f'Individually: {c}' for c in C), *(f'Jointly: {c}' for c in C)], rows)
RU = ('Counting', 'Rarity weights', 'Likelihood weights', 'All five true', 'At least four true')
v = {m: A([D['rules'][m][p] for p in P8]) for m in order}
write('S19', ['Method', *RU], [[nm(m), *map(f1, v[m].mean(0))] for m in order] + [['Populations with SecondSight first', *(first(v['SecondSight'][:, k], [v[m][:, k] for m in oth]) for k in range(5))]])
per_population('S20', lambda m, i, p: D['look'][m][p], methods=['SecondSight, aimed'] + order)
LAB = {'0': 'Low use', '1': 'Medium use', '2': 'High use', 'Education': 'Education', 'Office': 'Offices'}
G = [(POP[p], LAB[g], D['similar'][f'{p}-{g}']) for p in P8 for g in LAB if f'{p}-{g}' in D['similar']] + [('Electricity', f'Site {k}', D['site'][k]) for k in ('Rat', 'Hog', 'Fox', 'Bull')]
write('S21', ['Population', 'Group', 'Meters', 'SecondSight', 'Strongest other method', ''], [[a, b, x['n'], f1(x['rate']['SecondSight']), f1(x['rate'][best(x['rate'])]), nm(best(x['rate']))] for a, b, x in G])
rows = []
for p in [p for p in P8 if p in D['seasons']]:
    x = D['seasons'][p]
    w = np.array_split(np.arange(x['T1'], x['week'].max() + 1), 4)
    per = lambda m: [x['per'][m][np.isin(x['week'], v)].mean() for v in w] + [x['rate'][m]]
    rows += [[POP[p], 'SecondSight', *map(f1, per('SecondSight'))], [POP[p], 'Strongest other', *map(f1, np.max([per(m) for m in oth], 0))]]
write('S22', ['Population', 'Method', '1st quarter', '2nd', '3rd', '4th', 'All'], rows)
g = lambda k, q, m: A([D[k][q][m][p] for p in P8])
K = [('lost', .1), ('lost', .3), ('lost', .5), ('noise', .1), ('noise', .2), ('noise', .3)]
write('S23', ['Method', 'Complete data', *(f'{k} {100 * q:.0f}%' for k, q in K)], [[nm(m), f1(np.mean(D['pick'][m])), *(f1(g(k, q, m).mean()) for k, q in K)] for m in order]
      + [['Populations with SecondSight first', first(D['pick']['SecondSight'], [D['pick'][m] for m in oth]), *(first(g(k, q, 'SecondSight'), [g(k, q, m) for m in oth]) for k, q in K)]])
S7 = [m for m in order if m in D['flip']]
near, fl = {m: A([D['near'][m][p] for p in P8]) for m in order}, {m: A(D['flip'][m]) for m in S7}
write('S24', ['Method', *(f'Close to the threshold, {100 * x:.0f}%' for x in D['wrong']), *(f'Inverted at random, {100 * x:.0f}%' for x in D['flips'][1:5])],
      [[nm(m), *map(f1, near[m].mean(0)), *map(f1, fl[m].mean(0)[1:5])] for m in S7]
      + [['Populations with SecondSight first', *(first(near['SecondSight'][:, k], [near[m][:, k] for m in oth]) for k in range(5)), *(first(fl['SecondSight'][:, k], [fl[m][:, k] for m in S7[1:]]) for k in range(1, 5))]])
big = [i for i, p in enumerate(P8) if D['size of data'][p]['test'] >= 400]
write('S25', ['Method', *(f'M={k}' for k in D['sizes'])], [[nm(m), *map(f1, A([D['size'][m][i] for i in big]).mean(0))] for m in order])
rows = [['Sentences', *(1, 2, 3, 5, 7, 10)]] + [[nm(m), *(f1(np.mean([D['length'][p][m, k] for p in P3])) for k in (1, 2, 3, 5, 7, 10))] for m in ('SecondSight', 'Querier network', 'Speaker network', 'SHAP', 'Anchors', 'Track record', 'Diverse extremes', 'Utility letter')]
for part, K, t in (('history', (0, 1, 2, 4, 8, 16), 'Past weeks'), ('library', (25, 50, 100, 200, 400), 'Reference buildings')):
    rows += [[t, *K]] + [[nm(m), *(f1(np.mean([D[part][p][m, k] for p in D[part]])) for k in K)] for m in ('SecondSight', 'SHAP', 'Diverse extremes', 'Track record', 'Anchors')]
write('S26', rows[0], rows[1:])
write('S27', ['Trained on', *HEAD], [[POP[p], *map(f1, D['transfer'][i])] for i, p in enumerate(P8)])
rows = []
for t, x in (('Without the total use', {p: {m: D['nolevel'][m][p] for m in D['nolevel']} for p in P8}), ('Without technical traits', D['plain'])):
    a, b = [x[p]['SecondSight'] for p in P8], [x[p][best(x[p])] for p in P8]
    rows += [[f'{t}: SecondSight', *map(f1, a), f1(np.mean(a))], [f'{t}: strongest other method', *map(f1, b), f1(np.mean(b))]]
write('S28', ['Method', *HEAD, 'Mean'], rows)


def holm(p):
    k, o, r = sorted(p, key=p.get), {}, 0
    for i, m in enumerate(k):
        r = max(r, min(1, p[m] * (len(k) - i)))
        o[m] = r
    return o


rows = [[nm(m), *map(f1, D['saving'][m]), f1(np.mean(D['saving'][m])), *(f1(np.mean(D['weights'][l][m])) for l in (1., 4.)), '' if m == 'SecondSight' else f"{D['pooled'][m]:.1e}"] for m in order]
for t, v in (('Hours of use only', D['tariff only']['all hours', 1]), ('Readings of the past month', D['own'][1])):
    rows.append([t, *map(f1, v), f1(np.mean(v)), '', '', ''])
rows.append(['Adjusted p, strongest other', *(f"{holm(D['p_saving'][p])[max(oth, key=lambda m: D['saving'][m][i])]:.3f}" for i, p in enumerate(P8)), '', '', '', ''])
write('S29', ['Method', *HEAD, 'Mean', 'Weight e^v', 'Weight e^4v', 'Pooled p'], rows)
rows = []
for i, p in enumerate(P8):
    c = D['cal'][p]
    rows.append((np.mean(c['raw']), D['pick']['SecondSight'][i], spearmanr(c['raw'], c['real'])[0], *(D['cover'][k][i] for k in (.1, .3, .5)), spearmanr([D['pick'][m][i] for m in order], [D['saving'][m][i] for m in order])[0]))
rows.append(tuple(np.mean(rows, 0)))
write('S30', ['Population', 'Predicted', 'Actual', 'Correlation of reports', 'Best 10%', 'Best 30%', 'Best 50%', 'Correlation with saving'],
      [[t, f1(r[0]), f1(r[1]), f'{r[2]:.2f}', f1(r[3]), f1(r[4]), f1(r[5]), f'{r[6]:.2f}'] for t, r in zip(HEAD + ['Mean'], rows)])
m3 = lambda f: np.mean([f(p) for p in P3], 0)
rows = []
for c in CAPS:
    a, b, d = m3(lambda p: D['cap'][p][c]), m3(lambda p: D['capsave'][p][c]), m3(lambda p: D['dial'][p][c])
    rows.append(['None' if c == 1 else f'{100 * c:.0f}', '' if c == 1 else f1(m3(lambda p: D['checks'][p][c])), f1(a[0]), f1(b[2]), f1(a[1]), f1(d[2]), f1(b[0])])
write('S31', ['Cap', 'Reports above the cap', 'Mean rate', '95th percentile', 'Likelihood', 'Still true', 'Saving'], rows + [['Random', '', f1(D['random'][1]), '', '', '', f1(D['random'][0])]])
PL = ('london', 'swiss', 'denmark')
lm = lambda t, m: np.mean([D['llm'][t, p, m]['per'].mean() for p in PL])
ot = lambda m: f1(np.mean([D['llm']['q17', p, 'plain']['others'][m].mean() for p in PL]))
write('S32', ['Selection', 'Test not explained', 'Test explained'], [['Model with 1.7 billion parameters', f1(lm('q17', 'plain')), f1(lm('q17', 'told'))], ['Model with 4 billion parameters', f1(lm('q4', 'plain')), f1(lm('q4', 'told'))],
                                                                      ['Random facts', ot('Random facts'), ''], ['SecondSight', ot('SecondSight'), '']])
u, F = D['use'].mean(0), D['flow'] / D['flow'].sum()
write('S33', ['Trait or fraction q', 'Share of the trait', 'Strongest true claim', 'Chosen claim'], [[trait(NAMES[j]), f1(u[j]), '', ''] for j in np.argsort(-u)[:5]] + [[q, '', f1(F[i].sum()), f1(F[:, i].sum())] for i, q in enumerate(('50%', '25%', '10%', '5%'))])
print('tables written to', out)
