"""Numbers that are stated in the text of the article and of the supplementary material and are not in a table.

usage: python stated_values.py CACHE DATA.npy OUT.txt"""
import sys, os, pickle, numpy as np
from scipy.stats import wilcoxon
from core import Pop
from traits import IX, J, LV
C, data, out = sys.argv[1:4]
D = np.load(data, allow_pickle=True).item()
P8, L = D['pops'], []
say = lambda *a: L.append(' '.join(str(x) for x in a))
pc = lambda x, d=1: np.round(100 * np.array(x, float), d).tolist()
m8 = lambda v: float(np.mean([v[p] for p in P8]))
new = [4, 5, 6, 7]                                                                        # populations that did not influence any design decision

say('ARTICLE')
a, b = D['pick']['SecondSight'], D['pick']['Querier network']
say('identification rate, SecondSight and Sequential network:', pc([np.mean(a), np.mean(b)]), '| lead in the last four populations:', pc(np.mean([a[i] - b[i] for i in new])))
say('SecondSight after 1, 4, 12, 26 weeks:', pc(np.mean(D['lag']['SecondSight'], 0)))
say('sentences of SecondSight still true and true for another building:', pc([np.mean([v[k] for v in D['all']['SecondSight']]) for k in (2, 3)]), '| random facts, true for another building:', pc(np.mean([v[3] for v in D['all']['Random facts']])))
for m in ('SecondSight', 'Querier network', 'Speaker network'):
    say('  loss by dependence,', m, pc(np.mean([v[1] - v[0] for v in D['indep'][m]])))
say('49 most similar buildings, SecondSight and strongest other method by mean:', pc([m8(D['look']['SecondSight']), max(m8(D['look'][m]) for m in D['order'][1:])]))
say('saving, SecondSight and Sequential network:', pc([np.mean(D['saving'][m]) for m in ('SecondSight', 'Querier network')]), '| bill relative to a random tariff, SecondSight and best tariff: -', pc([np.mean(v) for v in D['bill']]))

say('\nSUPPLEMENTARY MATERIAL')
say('S1  rate with an unlimited group minus rate with the finite group, SecondSight:', pc(np.mean([v[0] for v in D['indep']['SecondSight']]) - np.mean(a)))
j, HOURS = IX['change of peak hour since last week'], ('hour of the peak', 'hour of the trough')
again, empty, stated = [], [], []
for p in P8:
    P = Pop(f'{C}/pop/{p}.npz', seed=0)
    t = P.T[P.test][:, P.T1:, j]                                                          # "peak has shifted later relative to most others"
    again.append((t[:, :-1] & t[:, 1:]).sum() / t[:, :-1].sum())
    empty.append((np.load(f'{C}/pop/{p}.npz')['X'].mean(2) <= 0).mean())
    F = np.load(f'{C}/pop/{p}_F.npy')[:, 1:].copy()                                       # sentences whose stated number of buildings does not lie strictly beyond the building
    for n in HOURS:
        F[:, :, IX[n]] = np.floor(F[:, :, IX[n]] + 1e-6)
    F[:, :, j] = np.round(F[:, :, j])
    v = []
    for q in pickle.load(open(f'{C}/main/main_{p}_0.pkl', 'rb'))['reports']:
        for s in q['S']['SecondSight']:
            r, x = F[P.ref, q['w'], s % J], F[q['h'], q['w'], s % J]
            v.append(((r < x).mean() if s // J < 4 else (r > x).mean()) < 1 - LV[(s // J) % 4] - 1e-9)
    stated.append(np.mean(v))
say('S2  shift of the peak true again in the following week:', dict(zip(P8, pc(again))))
say('S2  weeks without any use:', dict(zip(P8, pc(empty, 2))), '| sentences of SecondSight that state the rank:', pc(np.mean(stated)))
for p, g in D['gap statistics'].items():
    say('S3  gaps,', p, f"share {100 * g['share']:.2f} %, median {g['median_hours']:.0f} h, longest {g['longest_hours'] / 24:.0f} days")
say('S3  rate of SecondSight with gaps filled from the past minus main comparison, first split:', {p: pc(D['gaps'][p]['rate']['SecondSight'] - D['splits'][p]['SecondSight'][0], 2) for p in P8 if p in D['gaps']},
    '| SecondSight first in', sum(x['rate']['SecondSight'] == max(v for m, v in x['rate'].items() if m != 'Hindsight') for x in D['gaps'].values()), 'of', len(D['gaps']))
n = 0
for p in D['gaps']:
    X, Y = (np.load(f'{C}/pop/{q}.npz')['X'] for q in (p, p + '-past'))
    c = (~np.isclose(X, Y, rtol=1e-5, atol=1e-7)).any(2)
    n += sum(c[q['h'], q['w'] + 1] for s in range(3) for q in pickle.load(open(f'{C}/main/main_{p}_{s}.pkl', 'rb'))['reports'])
say('S3  reports whose week of writing changes:', int(n), 'of', sum(v['reports'] for v in D['size of data'].values()))
say('S4  pooled horizons minus mean of four separate rates:', pc(np.mean(D['pooled horizons'][:, 0] - D['pooled horizons'][:, 1]), 2))
say('S5  sentences that are not true in the week of writing, largest share of a method in a population:', pc(max(D['not true now'])))
say('S6  individual selection by the rate of a single sentence:', pc(np.mean(D['single rate'])), '| most likely to remain true, still true and true for others:', pc(D['lasting']))
say('S6  reports with two sentences of similar meaning:', pc(m8(D['repeats'])))
say('S6  no past week, with and without the weekly changes in the model:', pc([np.mean([D['checks'][p][k] for p in D['checks']]) for k in ('with weekly changes', 'without weekly changes')]), '| weekly changes used:', sum(v['changes used'] for v in D['checks'].values()))
say('S6  reports for the tariff only, rate with the strongest and the next weaker claims:', pc([np.mean(D['tariff only rate'][k]) for k in (0, 1)]), '| saving:', {f'{k[0]}, {k[1]}': pc(np.mean(v)) for k, v in D['tariff only'].items()})
say('S7  second report: sentences used again', pc(m8(D['fresh']['same sentences'])), '| rate without and with five new traits', pc([m8(D['fresh']['free']), m8(D['fresh']['new traits'])]))
e = [i for i, p in enumerate(P8) if p not in ('bdg_chilledwater', 'bdg_steam', 'denmark')]
say('S7  saving in the populations with electricity meters:', pc([np.mean([D['saving'][m][i] for i in e]) for m in ('SecondSight', 'Querier network')]))
say('S7  cap of 10 % minus random true sentences, 2.5, 50, 97.5 percentiles: saving', pc(D['cap against random'][:, 0]), 'identification rate', pc(D['cap against random'][:, 1]))
for t in ('q17', 'q4'):
    for q in ('plain', 'told'):
        x = [D['llm'][t, p, q] for p in ('london', 'swiss', 'denmark')]
        v = np.concatenate([y['per'] for y in x])
        say(f'S7  language model {t}, instruction {q}: p against random facts', round(float(wilcoxon(v, np.concatenate([y['others']['Random facts'] for y in x])).pvalue), 3))
say('S8  sentences about a change since the last week:', pc(np.mean(D['use'][:, 43:].sum(1)), 2), '| all five sentences true for another building:', pc([m8(D['fit']['fit later', m]) for m in ('SecondSight', 'Querier network')]))
F = D['flow'] / D['flow'].sum()
say('S8  sentences with a stronger true claim than the half:', pc(F[1:].sum()), '| of these, more cautious than the strongest:', pc(np.tril(F, -1).sum() / F[1:].sum()))
open(out, 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
