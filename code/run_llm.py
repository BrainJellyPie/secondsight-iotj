"""An open language model selects the sentences. It reads the 48 facts of the week (the strongest true wording of each trait, with this week's percentile and the
eight-week average) and picks five. Prompt "plain" asks for a useful, personal report; prompt "told" also explains the test.

usage: python run_llm.py CACHE OUT model tag n_reports population [population ...]   (continues after the reports that are already in the output file)"""
import sys, os, re, copy, json, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from core import *
from traits import *
from scipy.special import ndtr

cache, out, model, tag, nrep = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
torch.set_num_threads(int(os.environ.get('NT', 2)))
tok = AutoTokenizer.from_pretrained(model)
net = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).eval()
ASK = {'plain': 'Choose the five facts that make the most useful and most personal weekly report for this customer.',
       'told': 'Choose the five facts for a report that must fit this building and nobody else. In the coming weeks and months a stranger will check the five facts against '
               'new data of 50 buildings and must recognise this building because more of its facts are still true. Avoid facts that fit many buildings and facts that will not last.'}


def fact(P, h, w, j):
    s = tight(P.U[h, w], j)
    u, m = P.U[h, w, j], ndtr(P.hm[h, w, j])
    t = words(s)
    return s, f'{t[3:-1]} ({100 * u:.0f}, {100 * m:.0f})'


def run(P, h, w, seed):
    """Both prompts for one report. They share the list of facts, so that the model reads it once."""
    rng = np.random.default_rng(seed)
    o = rng.permutation(J)
    F = [fact(P, h, w, j) for j in o]
    X = {}
    for mode in ASK:
        msg = [{'role': 'system', 'content': 'You write weekly energy reports for the customers of a utility.'},
               {'role': 'user', 'content': 'Facts about one building this week, compared with similar buildings. In brackets: the share of comparable buildings it lies above this week, and its average over the past two months, in percent.\n' + '\n'.join(f'{i + 1}. {f[1]}' for i, f in enumerate(F)) + f'\n\n{ASK[mode]} Answer only with the five fact numbers, separated by commas.'}]
        X[mode] = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors='pt', return_dict=True, enable_thinking=False)['input_ids']
    a, b = X.values()
    n = min(a.shape[1], b.shape[1])
    n = int((a[0, :n] != b[0, :n]).nonzero()[0])                                         # length of the shared beginning
    R = {}
    with torch.no_grad():
        kv = net(a[:, :n], use_cache=True, logits_to_keep=1).past_key_values
        for mode, x in X.items():
            y = net.generate(input_ids=x, attention_mask=torch.ones_like(x), past_key_values=copy.deepcopy(kv), max_new_tokens=28, do_sample=False, pad_token_id=tok.eos_token_id)
            t = tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)
            v = list(dict.fromkeys(int(q) - 1 for q in re.findall(r'\d+', t) if 1 <= int(q) <= J))[:5]
            k, r = len(v), np.random.default_rng(seed + 1)
            for i in r.permutation(J):                                                   # an answer with fewer than five valid numbers is completed at random
                if len(v) < 5 and i not in v:
                    v.append(int(i))
            R[mode] = [F[i][0] for i in v], t, k, x.shape[1], v
    return R


for name in sys.argv[6:]:
    P = Pop(f'{cache}/pop/{name}.npz', seed=0)
    f = f'{out}/llm_{tag}_{name}.jsonl'
    done = {(d['h'], d['w']) for d in map(json.loads, open(f)) if d['mode'] == 'told'} if os.path.exists(f) else set()
    rep = P.reports(150, 2)
    rep = [rep[i] for i in np.random.default_rng(3).permutation(len(rep))[:nrep]]         # a random subset of the reports of the main comparison
    for h, w in rep:
        if (h, w) in done:
            continue
        t0 = time.time()
        R = run(P, h, w, h * 1000 + w)
        with open(f, 'a') as o:
            for mode, (S, a, k, nt, v) in R.items():
                o.write(json.dumps(dict(h=h, w=w, mode=mode, S=[int(s) for s in S], answer=a, valid=k, places=[int(i) + 1 for i in v], tokens=nt, seconds=round((time.time() - t0) / 2, 1))) + '\n')
