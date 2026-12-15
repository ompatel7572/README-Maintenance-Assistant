"""Final evidence consolidation: no model or policy selection. Human review is never fabricated."""
from .common import *
from . import data, policy, rules, retrieval, verifier
from collections import defaultdict
from sklearn.metrics import cohen_kappa_score
import shutil


def review_packet(source, root):
    root = Path(root)
    out = root/'results/04_analysis'
    out.mkdir(parents=True, exist_ok=True)
    m = data.manifest(root)
    p = read(root/'results/03_cascade/final_test_predictions.csv')
    a = p[p.method == 'r1'][['case_id', 'repo_key', 'label', 'keep']].rename(columns={
                                                                             'keep': 'r1'})
    b = p[p.method == 'proposed'][['case_id', 'keep', 'routed']].rename(columns={
                                                                        'keep': 'final'})
    d = a.merge(b, on='case_id', validate='one_to_one')
    d['stratum'] = d.label.astype(
        str)+d.r1.astype(int).astype(str)+d.final.astype(int).astype(str)
    d['hash'] = d.case_id.map(lambda k: hashlib.sha256(
        ('review42:'+k).encode()).hexdigest())
    pools = {s: g.sort_values('hash') for s, g in d.groupby('stratum')}
    selected = []
    repos = set()
    ids = set()
    # Prefer distinct repositories; for empty/underfilled strata round-robin reallocate.

    def add(s, distinct=True):
        for x in pools[s].itertuples():
            if x.case_id in ids or (distinct and x.repo_key in repos):
                continue
            selected.append(x)
            ids.add(x.case_id)
            repos.add(x.repo_key)
            return True
        return False
    for s in sorted(pools):
        for _ in range(4):
            if not add(s):
                add(s, False)
    while len(selected) < 32:
        old = len(selected)
        for s in sorted(pools):
            if len(selected) == 32:
                break
            if not add(s):
                add(s, False)
        if len(selected) == old:
            break
    selected = sorted(selected, key=lambda x: x.hash)
    keymap = {x.case_id: dict(review_id=f'PR{i+1:02}', case_id=x.case_id, stratum=x.stratum,
                              label=x.label, r1=x.r1, final=x.final, routed=x.routed) for i, x in enumerate(selected)}
    rows = []
    for k, r in data.records(source, m, ids):
        rows.append(dict(review_id=keymap[k]['review_id'], case_id=k, readme=r.get('readme_base'), source_patches=data.usable(
            r), instructions='Assess plausible README maintenance need from visible evidence only: Yes / No / Insufficient evidence. Do not inspect historical README changes or model predictions.'))
    jsonl(out/'maintenance_review_packet.jsonl',
          sorted(rows, key=lambda x: x['review_id']))
    csv(out/'maintenance_review_key_PRIVATE.csv', pd.DataFrame(keymap.values()))
    csv(out/'maintenance_review_sampling.csv', d.groupby('stratum').size().rename('population').reset_index().merge(
        pd.DataFrame(keymap.values()).groupby('stratum').size().rename('sample').reset_index(), on='stratum', how='left').fillna(0))
    reviewdir = root/'reviews'
    reviewdir.mkdir(exist_ok=True)
    for who in ('A', 'B'):
        f = reviewdir/f'maintenance_reviewer_{who}.csv'
        if not f.exists():
            csv(f, pd.DataFrame({'review_id': [x['review_id'] for x in sorted(
                rows, key=lambda x: x['review_id'])], 'assessment': '', 'notes': ''}))
    return len(rows)


def agreement(root):
    root = Path(root)
    out = root/'results/04_analysis'
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, allowed in [('rules', {'valid', 'invalid', 'uncertain'}), ('maintenance', {'yes', 'no', 'insufficient evidence'})]:
        files = [root/'reviews'/f'{name}_reviewer_{x}.csv' for x in ('A', 'B')]
        require(all(f.exists() for f in files),
                'Generate review packets first')
        a, b = [pd.read_csv(f, dtype=str).fillna('') for f in files]
        require(a.review_id.is_unique and b.review_id.is_unique and set(
            a.review_id) == set(b.review_id), 'Review IDs mismatch')
        d = a.merge(b, on='review_id', suffixes=(
            '_A', '_B'), validate='one_to_one')
        x = d.assessment_A.str.lower().str.strip()
        y = d.assessment_B.str.lower().str.strip()
        require(set(x)-allowed-{''} == set() and set(y) -
                allowed-{''} == set(), 'Unexpected reviewer category')
        valid = x.isin(allowed) & y.isin(allowed)
        g = d.loc[valid].copy()
        status = 'complete' if valid.all() else 'pending'
        res = dict(review=name, expected=len(d), paired_completed=int(valid.sum()), status=status, agreement=float((x[valid] == y[valid]).mean()) if valid.any(
        ) else None, kappa=float(cohen_kappa_score(x[valid], y[valid])) if valid.sum() > 1 and len(set(x[valid]) | set(y[valid])) > 1 else None)
        g['agreed'] = x[valid] == y[valid]
        csv(out/f'{name}_paired_review_results.csv', g)
        disagree = g[~g.agreed][['review_id', 'assessment_A',
                                 'assessment_B', 'notes_A', 'notes_B']].copy()
        adj = root/'reviews'/f'{name}_adjudication.csv'
        if not adj.exists():
            disagree['final_assessment'] = ''
            disagree['resolution_notes'] = ''
            csv(adj, disagree)
        else:
            old = pd.read_csv(adj, dtype=str).fillna('')
            new = disagree[~disagree.review_id.isin(old.review_id)].copy()
            new['final_assessment'] = ''
            new['resolution_notes'] = ''
            if len(new):
                csv(adj, pd.concat([old, new], ignore_index=True))
        if adj.exists():
            ad = pd.read_csv(adj, dtype=str).fillna('')
            require(ad.review_id.is_unique, 'Adjudication duplicates')
            final = {k: v.strip().lower() for k, v in zip(
                ad.review_id, ad.final_assessment) if v.strip()}
            require(set(final.values()) <= allowed,
                    'Invalid adjudicated category')
            g['adjudicated'] = np.where(g.agreed, g.assessment_A.str.strip(
            ).str.lower(), g.review_id.map(final).fillna(''))
            csv(out/f'{name}_adjudicated_results.csv', g)
            res['adjudicated_count'] = int(g.adjudicated.isin(allowed).sum())
            res['adjudicated_distribution'] = g.loc[g.adjudicated.isin(
                allowed), 'adjudicated'].value_counts().to_dict()
        summaries.append(res)
    dump(out/'human_review_status.json', summaries)
    return summaries


def qualitative(source, root):
    root = Path(root)
    out = root/'results/04_analysis'
    m = data.manifest(root)
    sets = [('development', root/'results/03_cascade/matched_policy_predictions.csv', root/'cache/development_contexts', root/'results/02_verification/paired_verifier_scores.csv'),
            ('test', root/'results/03_cascade/final_test_predictions.csv', root/'cache/frozen_test_contexts', root/'results/03_cascade/test_verifier_scores.csv')]
    report = []
    for scope, pth, cache, sp in sets:
        p = read(pth)
        a = p[p.method == 'raw_matched'][['case_id', 'label',
                                          'keep', 'routed']].rename(columns={'keep': 'raw_keep'})
        b = p[p.method == 'structured_matched'][['case_id', 'keep']].rename(
            columns={'keep': 'structured_keep'})
        d = a.merge(b, on='case_id', validate='one_to_one').merge(read(sp)[
            ['case_id', 's1_raw', 's1_structured', 'rule_active', 'context_changed']], on='case_id', how='left', validate='one_to_one')
        d = d[d.routed].copy()
        d['category'] = np.select([(d.raw_keep != d.label) & (d.structured_keep == d.label), (d.raw_keep == d.label) & (d.structured_keep != d.label), d.rule_active.eq(False), d.context_changed.eq(
            True) & d.raw_keep.eq(d.structured_keep)], ['corrected_historical_error', 'introduced_historical_error', 'fallback', 'changed_context_same_decision'], default='other')
        csv(out/f'{scope}_paired_decision_changes.csv', d)
        selected = d[d.category != 'other'].sort_values(
            'case_id').groupby('category').head(2)
        lookup = selected.set_index('case_id').to_dict('index')
        contexts = {}
        for f in sorted(cache.glob('part_*.json')):
            for x in json.loads(f.read_text())['rows']:
                if x['case_id'] in lookup:
                    contexts[x['case_id']] = x
        for k, r in data.records(source, m, lookup):
            x = contexts.get(k, {})
            a = rules.audit_record(r)
            report.append(dict(scope=scope, case_id=k, **lookup[k], rules=a['rules'][:20], raw_query=x.get('raw_query'), structured_query=x.get('structured_query'), raw_sections=x.get('raw_sections'), structured_sections=x.get(
                'structured_sections'), source_patches={p: d[:8000] for p, d in list(data.usable(r).items())[:3]}, note='Correctness refers to historical labels, not proven maintenance need. Selected examples require human interpretation.'))
    amb = m[(m.split == 'validation') & (~m.evidence_available)
            & (m.label == 1)].sort_values('case_id').head(1)
    for k, r in data.records(source, m, amb.case_id):
        report.append(dict(scope='development', case_id=k, category='ambiguous_missing_verification_evidence', historical_label=1, readme=(r.get('readme_base') or '')[:10000], source_patches={
                      p: d[:6000] for p, d in list((r.get('files_patch') or {}).items())[:3] if not data.DOC.search(p)}, note='Historical update with unavailable verifier evidence; maintenance need is not established.'))
    jsonl(out/'qualitative_cases.jsonl', report)
    return len(report)


def robustness(source, root):
    root = Path(root)
    out = root/'results/04_analysis'
    m = data.manifest(root)
    p = read(root/'results/03_cascade/final_test_predictions.csv')
    test = m.query("split=='test'")
    rulesrows = []
    for k, r in data.records(source, m, test.case_id):
        a = rules.audit_record(r)
        rulesrows.append(dict(case_id=k, rule_applicable=bool(
            retrieval.structured_query(a['rules'], verifier.CFG)), rule_count=a['rule_count']))
    a = pd.DataFrame(rulesrows)
    csv(out/'test_rule_coverage.csv', a)
    d = p.merge(test[['case_id', 'r1_selected_other_doc', 'pr_doc_edit_cue_after_mask', 'r1_source_readme_mention',
                'evidence_available']], on='case_id', validate='many_to_one').merge(a, on='case_id', validate='many_to_one')
    groups = {'all': np.ones(len(d), bool), 'no_other_doc': ~d.r1_selected_other_doc, 'no_metadata_cue': ~d.pr_doc_edit_cue_after_mask, 'no_source_readme_cue': ~d.r1_source_readme_mention, 'clean_subset': ~(
        d.r1_selected_other_doc | d.pr_doc_edit_cue_after_mask | d.r1_source_readme_mention), 'rule_applicable': d.rule_applicable, 'no_rule': ~d.rule_applicable, 'evidence_available': d.evidence_available, 'evidence_unavailable': ~d.evidence_available}
    summary = []
    boot = []
    for name, mask in groups.items():
        q = d[mask]
        for method, g in q.groupby('method'):
            summary.append(
                dict(cohort=name, method=method, **policy.metrics(g)))
        if q.label.nunique() == 2 and set(['r1', 'proposed']) <= set(q.method):
            boot.extend(dict(cohort=name, **x)
                        for x in policy.paired_decisions(q, 'r1', 'proposed'))
    csv(out/'subgroup_metrics.csv', pd.DataFrame(summary))
    csv(out/'subgroup_bootstrap.csv', pd.DataFrame(boot))
    t = read(root/'results/03_cascade/final_test_metrics.csv')
    prev = []
    for x in t.itertuples():
        if x.method not in ('r1', 'proposed', 'unrestricted'):
            continue
        for pr in (.01, .02, .05, .1, .2, .5):
            tp = 1000*pr*x.recall
            fp = 1000*(1-pr)*x.FPR
            prev.append(dict(method=x.method, prevalence=pr, true_alerts_per1000=tp,
                        false_alerts_per1000=fp, precision=tp/(tp+fp) if tp+fp else np.nan))
    csv(out/'prevalence_sensitivity.csv', pd.DataFrame(prev))
    return pd.DataFrame(summary)


def report_figures(root):
    import matplotlib.pyplot as plt
    root = Path(root)
    out = root/'results/04_analysis'
    fig = root/'figures'
    fig.mkdir(exist_ok=True)
    b = read(root/'results/03_cascade/budget_sensitivity.csv')
    base = float(b.loc[b.budget == 0, 'FP'].iloc[0])
    b['fp_reduction'] = (base-b.FP)/base
    b['budget_label'] = b.budget.map(
        lambda x: 'All eligible' if x == 1 else f'{x:.0%}')
    for y, lab in [('recall', 'Recall'), ('fp_reduction', 'Relative FP reduction'), ('calls', 'SLM calls')]:
        ax = b.plot(x='call_rate', y=y, marker='o', legend=False)
        ax.set_xlabel('Observed SLM invocation rate')
        ax.set_ylabel(lab)
        if y == 'recall':
            ax.axhline(.98, linestyle='--', label='98% objective')
            ax.legend()
        ax.figure.tight_layout()
        ax.figure.savefig(fig/f'03_budget_{y}.png', dpi=180)
        plt.close(ax.figure)
    c = read(root/'results/01_screening/fusion_sensitivity.csv')
    ax = c.plot(x='classical_weight', y=['auc', 'ap'])
    ax.axvline(.75, linestyle='--')
    ax.figure.tight_layout()
    ax.figure.savefig(fig/'01_fusion_sensitivity.png', dpi=180)
    plt.close(ax.figure)
    c = read(root/'results/01_screening/classical_metrics.csv')
    full = float(c.loc[c.model == 'classical', 'auc'].iloc[0])
    a = c[c.model.str.startswith('without_')].copy()
    a['delta_auc'] = a.auc-full
    figure(fig/'01_feature_ablation.png', a, 'model',
           ['delta_auc'], 'AUC change vs full model')
    t = read(root/'results/03_cascade/operational_timing.csv')
    shared = t.query("stage=='r1_scan_features_models'").seconds.mean()
    rows = []
    for method, g in t.query("stage=='stage2_wall_clock'").groupby('method'):
        second = g.seconds.mean()
        n = int(g.PRs.iloc[0])
        N = int(t.query("stage=='r1_scan_features_models'").PRs.iloc[0])
        rows.append(dict(method=method, mean_stage1_seconds=shared, mean_stage2_seconds=second,
                    total_mean_seconds=shared+second, throughput_pr_per_second=N/(shared+second), calls=n))
    csv(out/'operational_summary.csv', pd.DataFrame(rows))
    figure(fig/'03_operational_cost.png', pd.DataFrame(rows), 'method',
           ['mean_stage1_seconds', 'mean_stage2_seconds'], 'Seconds (mean)')
    mr = read(root/'results/03_cascade/matched_recall.csv')
    for name, g in mr.groupby('method'):
        plt.plot(g.recall, g.FP, marker='o', label=name)
    plt.xlabel('Achieved recall')
    plt.ylabel('False positives')
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(fig/'03_matched_recall.png', dpi=180)
    plt.close()
    # Compact main tables are copied, not regenerated from rounded values.
    out.mkdir(parents=True, exist_ok=True)
    mapping = {'rq1': '01_screening/final_model_metrics.csv', 'rq2': '02_verification/verifier_metrics.csv', 'rq2_matched': '03_cascade/matched_policy_metrics.csv',
               'rq3': '03_cascade/final_test_metrics.csv', 'rq3_ci': '03_cascade/final_test_bootstrap.csv', 'dataset': '00_dataset/split_totals.csv'}
    for n, p in mapping.items():
        shutil.copy2(root/'results'/p, out/f'report_{n}.csv')


def export(root):
    root = Path(root)
    p = root/'README_Maintenance_All_Experiments.zip'
    temp = p.with_suffix('.tmp')
    include = ['results', 'manifests', 'figures',
               'src', 'tests', 'reviews', 'notebooks']
    models = []
    for f in (root/'models').rglob('*'):
        if f.is_file() and not any(x == 'checkpoints' for x in f.parts) and not f.name.endswith(('last_epoch.pt', '.tmp')):
            models.append(f)
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for name in include:
            for f in (root/name).rglob('*'):
                if f.is_file() and '__pycache__' not in f.parts and not f.name.endswith(('.tmp', '.zip')):
                    z.write(f, f.relative_to(root))
        for f in models:
            z.write(f, f.relative_to(root))
        for name in ['PROTOCOL.md', 'IMPLEMENTATION_DECISIONS.md', 'requirements-colab.txt', 'README.md']:
            f = root/name
            if f.exists():
                z.write(f, name)
    temp.replace(p)
    return p


def export_contexts(root):
    root = Path(root)
    p = root/'README_Maintenance_Context_Evidence.zip'
    tmp = p.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for f in (root/'cache').rglob('*.json'):
            if f.is_file():
                z.write(f, f.relative_to(root))
    tmp.replace(p)
    return p
