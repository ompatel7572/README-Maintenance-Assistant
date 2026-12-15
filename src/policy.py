"""RQ3: grouped calibration, matched policy contrasts, held-out evaluation and runtime."""
from .common import *
from . import data, screening, verifier
from sklearn.model_selection import GroupKFold
from collections import defaultdict
import math
import gc
BUDGETS = (0, .05, .10, .15, .20, .30, .50, 1.)
MARGINS = (.98, .985, .99, .995)
TARGETS = (.95, .97, .98, .985, .99)
GATES = (.95, .97, .98, .985, .99, .995, 1.)
RANDOM_SEEDS = (42, 43, 44, 45, 46)
GOAL = .98
PROPOSED = 'proposed'
SPECS = {'r1': ('r1', 0., 'lowest', None, 42), 'cheap': ('cheap', 0., 'lowest', None, 42), 'raw': ('cascade', .10, 'lowest', 's1_raw', 42),
         'proposed': ('cascade', .10, 'lowest', 's1_structured', 42), 'unrestricted': ('cascade', 1., 'lowest', 's1_structured', 42)}


def keys(ids, seed): return np.array([int(hashlib.sha256(
    f'{seed}:{k}'.encode()).hexdigest()[:16], 16) for k in ids], dtype=np.uint64)


def route(d, gate, budget, method, seed=42):
    ids = np.flatnonzero(np.asarray(gate, bool) &
                         d.evidence_available.to_numpy(bool))
    cap = math.floor(budget*len(d)+1e-10)
    out = np.zeros(len(d), bool)
    if not len(ids) or not cap:
        return out
    s = d.r1_score.to_numpy(float)[ids]
    h = keys(d.case_id.iloc[ids], seed)
    p = s if method == 'lowest' else abs(
        s-.5) if method == 'uncertainty' else h
    order = np.lexsort((h, p))
    out[ids[order[:cap]]] = True
    return out


def threshold(s, k):
    s = np.asarray(s, float)
    if k <= 0:
        return 2.
    if k > len(s):
        return None
    return float(np.partition(s, len(s)-k)[len(s)-k])


def apply(d, c, score=None):
    a = d.r1_score.to_numpy(float)
    available = d.evidence_available.to_numpy(bool)
    gate = a >= c['t1']
    routed = np.zeros(len(d), bool)
    if c['kind'] == 'cheap':
        gate = np.where(available, a >= c['t_available'], a >= c['t_missing'])
    if c['kind'] == 'cascade':
        routed = route(d, gate, c['budget'], c['route'], c['seed'])
    keep = gate.copy()
    if routed.any():
        v = d[score or c['score']].to_numpy(float)
        require(np.isfinite(v[routed]).all(), 'Routed verifier scores missing')
        keep[routed] = v[routed] >= c['t3']
    require((not np.any(keep & ~gate)) and (not np.any(routed & ~available)) and routed.sum(
    ) <= math.floor(c['budget']*len(d)+1e-10), 'Policy invariant failed')
    return gate, routed, keep


def eval_config(d, c, score=None):
    gate, rt, keep = apply(d, c, score)
    p = d[['case_id', 'repo_key', 'label']].copy()
    p['gate'] = gate
    p['routed'] = rt
    p['keep'] = keep
    return p


def metrics(p): return dict(**counts(p.label, p.keep), calls=int(p.routed.sum()),
                            call_rate=float(p.routed.mean()), gate_count=int(p.gate.sum()))


def fit(d, target, spec):
    kind, b, rt, col, seed = spec
    y = d.label.to_numpy(int)
    a = d.r1_score.to_numpy(float)
    av = d.evidence_available.to_numpy(bool)
    pos = y == 1
    npos = int(pos.sum())
    k = math.ceil(target*npos-1e-10)
    require(npos > 0, 'No positives in calibration')
    base = threshold(a[pos], k)
    opts = []

    def append(c):
        p = eval_config(d, c)
        m = metrics(p)
        opts.append((c, m))
    cfg = dict(kind=kind, budget=b, route=rt,
               score=col, seed=seed, t1=base, t3=2.)
    if kind == 'r1':
        append(cfg)
    elif kind == 'cheap':
        # Exact grid over positive-score thresholds for evidence-available and unavailable strata.
        # For each retained-positive allocation, use highest threshold retaining >= requested positives.
        pa = np.sort(a[pos & av])
        pm = np.sort(a[pos & ~av])
        na = np.sort(a[(y == 0) & av])
        nm = np.sort(a[(y == 0) & ~av])
        best = None
        for i in range(max(0, k-len(pm)), min(k, len(pa))+1):
            j = k-i
            ta = 2. if i == 0 else float(pa[-i])
            tm = 2. if j == 0 else float(pm[-j])
            fp = len(na)-np.searchsorted(na, ta) + \
                len(nm)-np.searchsorted(nm, tm)
            tp = len(pa)-np.searchsorted(pa, ta) + \
                len(pm)-np.searchsorted(pm, tm)
            tie = (fp, -tp, ta, tm)
            if best is None or tie < best[0]:
                best = (tie, ta, tm)
        append(dict(cfg, t_available=best[1], t_missing=best[2]))
    else:
        # Force the specified cascade instead of silently selecting R1-only.
        gates = sorted(set(
            [base]+[threshold(a[pos], math.ceil(g*npos-1e-10)) for g in GATES if g >= target]))
        v = d[col].to_numpy(float)
        for t1 in gates:
            g = a >= t1
            route_mask = route(d, g, b, rt, seed)
            require(np.isfinite(v[route_mask]).all(),
                    'Missing calibration score')
            forced = int(sum(g & ~route_mask & pos))
            t3 = threshold(v[route_mask & pos], k-forced)
            if t3 is not None:
                append(dict(cfg, t1=t1, t3=t3))
    require(opts, 'No calibration configuration')
    feasible = [x for x in opts if x[1]['recall'] >= target-1e-12]
    c, m = min(feasible, key=lambda x: (x[1]['FP'], -x[1]['TP'], x[1]['calls'], x[1]['gate_count'], x[0]['t1'], x[0]['t3'])
               ) if feasible else min(opts, key=lambda x: (-x[1]['TP'], x[1]['FP'], x[1]['calls'], x[0]['t1'], x[0]['t3']))
    return c


def choose_margin(cal, spec):
    options = []
    for margin in MARGINS:
        parts = []
        for fold in sorted(cal.fold.unique()):
            a = cal[cal.fold != fold]
            v = cal[cal.fold == fold]
            require(set(a.repo_key).isdisjoint(
                v.repo_key), 'Inner group overlap')
            parts.append(eval_config(v, fit(a, margin, spec)))
        mm = metrics(pd.concat(parts, ignore_index=True))
        options.append(dict(margin=margin, **mm))
    ok = [x for x in options if x['recall'] >= GOAL]
    best = min(ok, key=lambda x: (x['FP'], x['calls'], -x['TP'], abs(x['margin']-.985), x['margin'])) if ok else min(
        options, key=lambda x: (-x['TP'], x['FP'], x['calls'], abs(x['margin']-.985), x['margin']))
    return best['margin'], bool(ok), options


def nested(d, spec, name, margin_search=True, fixed_margin=.985):
    parts = []
    configs = []
    grid = []
    for outer in sorted(d.fold.unique()):
        cal = d[d.fold != outer]
        ev = d[d.fold == outer]
        require(set(cal.repo_key).isdisjoint(
            ev.repo_key), 'Outer group overlap')
        if margin_search:
            margin, feasible, opts = choose_margin(cal, spec)
        else:
            margin, feasible, opts = fixed_margin, None, []
        c = fit(cal, margin, spec)
        p = eval_config(ev, c)
        p['method'] = name
        p['fold'] = outer
        parts.append(p)
        configs.append(dict(method=name, fold=outer,
                       margin=margin, inner_feasible=feasible, **c))
        grid.extend(dict(method=name, outer_fold=outer, **x) for x in opts)
    p = pd.concat(parts, ignore_index=True)
    require(p.case_id.is_unique and len(p) == len(d), 'Nested cohort mismatch')
    return p, configs, grid


def development(root):
    root = Path(root)
    m = data.manifest(root)
    sample = read(root/'results/02_verification/slm_sample_manifest.csv')
    ev = sample[sample.role == 'cascade'][[
        'case_id', 'label', 'repo_key', 'evidence_available']]
    r1 = read(root/'results/01_screening/development_predictions.csv')[
        ['case_id', 'label', 'repo_key', 'hybrid']].rename(columns={'hybrid': 'r1_score'})
    s = read(root/'results/02_verification/paired_verifier_scores.csv')
    d = ev.merge(r1, on=['case_id', 'label', 'repo_key'], validate='one_to_one').merge(
        s, on=['case_id', 'label', 'repo_key'], how='left', validate='one_to_one')
    require(d.s1_structured.notna().equals(
        d.evidence_available), 'Score/evidence mismatch')
    d = d.sort_values('case_id').reset_index(drop=True)
    d['fold'] = -1
    for i, (_, v) in enumerate(GroupKFold(5).split(d, groups=d.repo_key)):
        d.loc[v, 'fold'] = i
    require(d.groupby('repo_key').fold.nunique().max() == 1, 'Fold overlap')
    return d


def paired_decisions(pred, base, other, n=2000):
    a = pred[pred.method == base]
    b = pred[pred.method == other]
    d = a.merge(b, on=['case_id', 'label', 'repo_key'],
                suffixes=('_a', '_b'), validate='one_to_one')
    require(len(d) == len(a) == len(b), 'Unpaired data')
    agg = []
    for _, g in d.groupby('repo_key'):
        aa = counts(g.label, g.keep_a)
        bb = counts(g.label, g.keep_b)
        agg.append([aa['TP'], aa['FP'], aa['FN'], bb['TP'], bb['FP'],
                   bb['FN'], g.routed_a.sum(), g.routed_b.sum()])
    A = np.array(agg, float)
    rng = np.random.default_rng(42)
    vals = []

    def calc(v):
        at, af, an, bt, bf, bn, ac, bc = v
        return [af-bf, (af-bf)/af if af else np.nan, bt/(bt+bn)-at/(at+an) if at+an and bt+bn else np.nan, bt/(bt+bf)-at/(at+af) if at+af and bt+bf else np.nan, ac-bc]
    point = calc(A.sum(0))
    for _ in range(n):
        vals.append(calc(A[rng.integers(len(A), size=len(A))].sum(0)))
    q = np.nanpercentile(vals, [2.5, 97.5], axis=0)
    return [dict(base=base, method=other, metric=m, delta=point[i], low=q[0, i], high=q[1, i], replicates=n) for i, m in enumerate(['absolute_fp_reduction', 'relative_fp_reduction', 'recall_delta', 'precision_delta', 'calls_saved'])]


def calibration(root):
    root = Path(root)
    out = root/'results/03_cascade'
    out.mkdir(parents=True, exist_ok=True)
    d = development(root)
    csv(out/'fold_manifest.csv', d[['case_id', 'repo_key', 'label', 'fold']])
    guard(root, 'policy_calibration', {'dataset': sha(root/'manifests/dataset_manifest.csv'), 'r1': sha(root/'results/01_screening/development_predictions.csv'), 'verifier': sha(
        root/'results/02_verification/paired_verifier_scores.csv'), 'budgets': BUDGETS, 'gates': GATES, 'margins': MARGINS, 'targets': TARGETS, 'random_seeds': RANDOM_SEEDS})
    specs = dict(SPECS)
    specs['uncertainty'] = ('cascade', .10, 'uncertainty', 's1_structured', 42)
    for seed in RANDOM_SEEDS:
        specs[f'random_{seed}'] = (
            'cascade', .10, 'random', 's1_structured', seed)
    parts = []
    configs = []
    grid = []
    frozen = {}
    for name, spec in specs.items():
        p, c, g = nested(d, spec, name)
        parts.append(p)
        configs += c
        grid += g
        margin, feasible, opts = choose_margin(d, spec)
        frozen[name] = dict(**fit(d, margin, spec),
                            margin=margin, cv_feasible=feasible)
        grid.extend(dict(method=name, outer_fold='full', **x) for x in opts)
        print(name, metrics(p), flush=True)
    p = pd.concat(parts, ignore_index=True)
    csv(out/'nested_predictions.csv', p)
    csv(out/'nested_configs.csv', pd.DataFrame(configs))
    csv(out/'calibration_grid.csv', pd.DataFrame(grid))
    table = pd.DataFrame([dict(method=n, **metrics(g))
                         for n, g in p.groupby('method')])
    base = int(table.loc[table.method == 'r1', 'FP'].iloc[0])
    table['relative_fp_reduction'] = (base-table.FP)/base
    csv(out/'nested_metrics.csv', table)
    # Matched raw vs structured comparison using each outer fold's raw control policy.
    matched = []
    for c in configs:
        if c['method'] != 'raw':
            continue
        ev = d[d.fold == c['fold']]
        for n, col in [('raw_matched', 's1_raw'), ('structured_matched', 's1_structured'), ('s2_raw_matched', 's2_raw'), ('s2_structured_matched', 's2_structured'), ('s2_no_rule_matched', 's2_no_rule')]:
            q = eval_config(ev, c, col)
            q['method'] = n
            matched.append(q)
    mp = pd.concat(matched, ignore_index=True)
    csv(out/'matched_policy_predictions.csv', mp)
    csv(out/'matched_policy_metrics.csv',
        pd.DataFrame([dict(method=n, **metrics(g)) for n, g in mp.groupby('method')]))
    boot = paired_decisions(mp, 'raw_matched', 'structured_matched')
    csv(out/'matched_policy_bootstrap.csv', pd.DataFrame(boot))
    boot = []
    for other in ['r1', 'cheap', 'raw', 'random_42', 'unrestricted']:
        boot += paired_decisions(p, other, 'proposed')
    csv(out/'nested_bootstrap.csv', pd.DataFrame(boot))
    bud = []
    for b in BUDGETS:
        spec = ('r1', 0., 'lowest', None, 42) if b == 0 else (
            'cascade', b, 'lowest', 's1_structured', 42)
        bp, _, _ = nested(d, spec, f'budget_{b}')
        bud.append(dict(budget=b, **metrics(bp)))
    csv(out/'budget_sensitivity.csv', pd.DataFrame(bud))
    mr = []
    for target in TARGETS:
        for name in ['r1', 'cheap', 'raw', 'proposed', 'unrestricted']:
            # Fixed target calibrated separately within each outer training fold; no target fitting on its validation labels.
            pp, _, _ = nested(d, SPECS[name], name,
                              margin_search=False, fixed_margin=target)
            mm = metrics(pp)
            mr.append(dict(target=target, method=name,
                      achieved=bool(mm['recall'] >= target), **mm))
    # Freeze actual newly generated model files and source.
    csv(out/'matched_recall.csv', pd.DataFrame(mr))
    files = [root/'manifests/dataset_manifest.csv', root/'results/01_screening/frozen_screening_config.json',
             root/'results/02_verification/slm_sample_manifest.csv']
    files += list((root/'src').glob('*.py'))
    files += [root/'models/r1/classical.joblib',
              root/'models/r1/joint_r16/best_head.pt']
    files += list((root/'models/r1/joint_r16/best_adapter').glob('*'))
    files += list((root/'models/verification/s1/best_adapter').glob('*'))
    files += [root/'results/01_screening/development_predictions.csv', root/'results/02_verification/paired_verifier_scores.csv',
              root/'PROTOCOL.md', root/'IMPLEMENTATION_DECISIONS.md', root/'requirements-colab.txt']
    files = [f for f in files if f.is_file()]
    receipt = dict(policies=frozen, source_and_model_hashes={str(f.relative_to(root)): sha(f) for f in files}, goal=GOAL, recall_margin=.005,
                   protocol='clean reproduction; retrospective previously inspected test; no test selection', config=dict(budgets=BUDGETS, gates=GATES, margins=MARGINS, random_seeds=RANDOM_SEEDS), environment=env())
    dump(out/'frozen_policy.json', receipt)
    figure(root/'figures/03_nested_metrics.png',
           table[table.method.isin(SPECS)], 'method', ['recall', 'precision'])
    return table


def verify_frozen(root):
    root = Path(root)
    f = root/'results/03_cascade/frozen_policy.json'
    d = json.loads(f.read_text())
    require(all(sha(root/p) == h for p,
            h in d['source_and_model_hashes'].items()), 'Frozen model/source/manifest hash changed')
    return d


def test(source, root):
    import torch
    root = Path(root)
    out = root/'results/03_cascade'
    frozen = verify_frozen(root)
    pol = frozen['policies']
    m = data.manifest(root).query("split=='test'")
    r1, t = screening.predict_r1(source, root, m)
    d = m[['case_id', 'repo_key', 'label', 'evidence_available']].merge(
        r1, on=['case_id', 'repo_key', 'label'], validate='one_to_one')
    csv(out/'test_r1_scores.csv', d)
    needed = set()
    routes = {}
    for n, c in pol.items():
        if c['kind'] == 'cascade':
            g = d.r1_score.to_numpy() >= c['t1']
            rt = route(d, g, c['budget'], c['route'], c['seed'])
            routes[n] = set(d.case_id[rt])
            needed |= routes[n]
    # Matched raw policy's routed set evaluated under both retrieval variants.
    needed |= routes['raw']
    ctx, ctxsec = verifier.context_batches(
        source, root, m[m.case_id.isin(needed)], 'frozen_test_contexts')
    model, tok = verifier.load_qwen(root, 's1')
    timing = []
    scores = pd.DataFrame({'case_id': [x['case_id'] for x in ctx], 'rule_active': [
                          x['rule_active'] for x in ctx], 'context_changed': [x['context_changed'] for x in ctx]})
    for col, field in [('s1_raw', 'raw_ids'), ('s1_structured', 'structured_ids')]:
        s, st = verifier.score_rows(model, tok, ctx, field)
        scores[col] = s
        timing.append(dict(method=col, **st))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    d = d.merge(scores, on='case_id', how='left', validate='one_to_one')
    csv(out/'test_verifier_scores.csv', d)
    parts = []
    for n, c in pol.items():
        q = eval_config(d, c)
        q['method'] = n
        parts.append(q)
    for n, col in [('raw_matched', 's1_raw'), ('structured_matched', 's1_structured')]:
        q = eval_config(d, pol['raw'], col)
        q['method'] = n
        parts.append(q)
    # Same-gate unrestricted comparison with the proposed policy's gate/threshold.
    c = dict(pol['proposed'], budget=1.)
    extra = set(d.case_id[route(d, d.r1_score >= c['t1'],
                1., c['route'], c['seed'])])-needed
    if extra:
        ex, _ = verifier.context_batches(
            source, root, m[m.case_id.isin(extra)], 'frozen_matched_unrestricted')
        model, tok = verifier.load_qwen(root, 's1')
        s, _ = verifier.score_rows(model, tok, ex, 'structured_ids')
        lookup = dict(zip([x['case_id'] for x in ex], s))
        d['s1_structured'] = d.s1_structured.fillna(d.case_id.map(lookup))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    csv(out/'test_verifier_scores.csv', d)
    q = eval_config(d, c)
    q['method'] = 'unrestricted_matched_gate'
    parts.append(q)
    p = pd.concat(parts, ignore_index=True)
    require(len(p) == len(d)*len(parts), 'Incomplete test')
    csv(out/'final_test_predictions.csv', p)
    table = pd.DataFrame([dict(method=n, **metrics(g))
                         for n, g in p.groupby('method')])
    base = int(table.loc[table.method == 'r1', 'FP'].iloc[0])
    table['relative_fp_reduction'] = (base-table.FP)/base
    csv(out/'final_test_metrics.csv', table)
    boot = []
    for a, b in [('r1', 'proposed'), ('cheap', 'proposed'), ('raw', 'proposed'), ('random_42', 'proposed'), ('unrestricted', 'proposed'), ('raw_matched', 'structured_matched'), ('unrestricted_matched_gate', 'proposed')]:
        boot += paired_decisions(p, a, b)
    b = pd.DataFrame(boot)
    csv(out/'final_test_bootstrap.csv', b)
    r = b.query(
        "base=='r1' and method=='proposed' and metric=='recall_delta'").iloc[0]
    dump(out/'recall_assessment.json', {'absolute_goal': .98, 'observed': float(table.loc[table.method == 'proposed', 'recall'].iloc[0]), 'relative_margin': .005, 'lower_ci': float(
        r.low), 'preservation_supported': bool(r.low > -.005), 'conditional_inference': 'Previously inspected test; intervals conditional on fitted models/policies'})
    dump(out/'offline_test_scoring.json', {'r1_seconds': t, 'paired_context_seconds': ctxsec,
         'diagnostic_score_cost': timing, 'policy_sha': sha(out/'frozen_policy.json')})
    figure(root/'figures/03_test_fp.png',
           table[table.method.isin(SPECS)], 'method', ['FP'], 'Historical false positives')
    return table


def measure_operational(source, root, repeats=2):
    """Actual selected-only inference, independent of offline diagnostic caches. Cold loads and warm processing separated."""
    import torch
    from transformers import AutoTokenizer
    root = Path(root)
    receipt = verify_frozen(root)
    m = data.manifest(root).query("split=='test'")
    out = root/'results/03_cascade'
    scores = read(out/'test_r1_scores.csv')
    p = read(out/'final_test_predictions.csv')
    measure = []
    # Repeat complete R1 stage on identical population, separately (includes source scan and model initialization).
    for j in range(repeats):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        r1, sec = screening.predict_r1(source, root, m)
        ref = scores.set_index('case_id').loc[r1.case_id].r1_score.to_numpy()
        require(np.max(abs(ref-r1.r1_score.to_numpy()))
                < .01, 'R1 timing replay mismatch')
        measure.append(dict(method='shared_r1', repeat=j, stage='r1_scan_features_models', seconds=sec, PRs=len(
            m), tokens=0, padded_tokens=0, peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30))
    for name in ['proposed', 'unrestricted']:
        c = receipt['policies'][name]
        routing_start = time.perf_counter()
        rt = route(scores, scores.r1_score >=
                   c['t1'], c['budget'], c['route'], c['seed'])
        routing_seconds = time.perf_counter()-routing_start
        ids = set(scores.case_id[rt])
        require(ids == set(p[(p.method == name) &
                p.routed].case_id), 'Routing replay mismatch')
        for j in range(repeats):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            wall_start = time.perf_counter()
            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV)
            bge = verifier.encoder()
            torch.cuda.synchronize()
            init = time.perf_counter()-t0
            start = time.perf_counter()
            rule_sec = context_sec = 0.
            contexts = []
            pending = []

            def flush():
                nonlocal context_sec
                rows, t = verifier.operational_context_block(pending, bge, tok)
                context_sec += t
                contexts.extend(rows)
                pending.clear()
            for k, rec in data.records(source, m, ids):
                t = time.perf_counter()
                rr = verifier.rules.audit_record(
                    rec, match_readme=False)['rules']
                q = verifier.r.structured_query(rr, verifier.CFG)
                rule_sec += time.perf_counter()-t
                pending.append((k, rec, rr, q))
                if len(pending) >= 16:
                    flush()
            if pending:
                flush()
            torch.cuda.synchronize()
            prep_total = time.perf_counter()-start
            del bge
            gc.collect()
            torch.cuda.empty_cache()
            t0 = time.perf_counter()
            model, tok = verifier.load_qwen(root, 's1')
            torch.cuda.synchronize()
            qinit = time.perf_counter()-t0
            v, st = verifier.score_rows(model, tok, contexts, 'structured_ids')
            total = time.perf_counter()-wall_start+routing_seconds
            reference = p[(p.method == name) & p.routed].set_index(
                'case_id').loc[[x['case_id'] for x in contexts]].keep.to_numpy(bool)
            flips = int(np.sum((v >= c['t3']) != reference))
            for stage, sec in [('routing', routing_seconds), ('bge_initialization', init), ('rule_extraction', rule_sec), ('retrieval_and_packing', context_sec), ('scan_and_other_preparation', max(0, prep_total-rule_sec-context_sec)), ('qwen_initialization', qinit), ('qwen_forward', st['seconds']), ('stage2_wall_clock', total)]:
                measure.append(dict(method=name, repeat=j, stage=stage, seconds=sec, PRs=len(ids), tokens=st['tokens'] if stage == 'qwen_forward' else 0, padded_tokens=st[
                               'padded_tokens'] if stage == 'qwen_forward' else 0, peak_gpu_gib=st['peak_gpu_gib'] if stage == 'qwen_forward' else np.nan, replay_decision_flips=flips))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    df = pd.DataFrame(measure)
    csv(out/'operational_timing.csv', df)
    sizes = []
    for pth in [root/'models/r1/classical.joblib', root/'models/r1/joint_r16', root/'models/verification/s1/best_adapter']:
        size = pth.stat().st_size if pth.is_file() else sum(x.stat(
        ).st_size for x in pth.rglob('*') if x.is_file() and 'last_epoch' not in x.name)
        sizes.append(dict(artifact=str(pth.relative_to(root)), bytes=size))
    csv(out/'artifact_sizes.csv', pd.DataFrame(sizes))
    dump(out/'hardware_environment.json', env())
    return df
