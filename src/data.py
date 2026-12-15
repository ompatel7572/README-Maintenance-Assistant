"""Dataset inventory: one manifest, historical split recipe, no historical cache dependency."""
from .common import *
from . import features as f, validity as v
from sklearn.model_selection import GroupShuffleSplit
from collections import Counter
import re
DOC = re.compile(
    r'(^|/)(readme[^/]*|docs?|documentation|changelog[^/]*|changes\.txt|release[-_ ]?notes[^/]*)(/|$)|\.(md|markdown|rst|adoc|asciidoc|mdx)$', re.I)
HUNK = re.compile(r'^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@', re.M)
CHANGE = re.compile(r'^[+-](?![+-])[^\r\n]*', re.M)
LANG = {'.py': 'Python', '.java': 'Java', '.js': 'JavaScript', '.jsx': 'JavaScript', '.ts': 'TypeScript', '.tsx': 'TypeScript', '.go': 'Go', '.rs': 'Rust', '.c': 'C', '.h': 'C/C++ header', '.cpp': 'C++', '.cc': 'C++',
        '.hpp': 'C++', '.cs': 'C#', '.rb': 'Ruby', '.kt': 'Kotlin', '.swift': 'Swift', '.php': 'PHP', '.scala': 'Scala', '.sh': 'Shell', '.dart': 'Dart', '.json': 'JSON', '.yaml': 'YAML', '.yml': 'YAML', '.toml': 'TOML'}


def raw_iter(source):
    source = Path(source)
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            for label, name in zip((1, 0), RAW):
                with z.open(next(n for n in z.namelist() if Path(n).name == name)) as fh:
                    for l in fh:
                        if l.strip():
                            yield label, json.loads(l)
    else:
        for label, name in zip((1, 0), RAW):
            with (source/name).open('rb') as fh:
                for l in fh:
                    if l.strip():
                        yield label, json.loads(l)


def usable(row):
    out = {}
    patches = row.get('files_patch') or {}
    patches = patches if isinstance(patches, dict) else {}
    for p, d in patches.items():
        if not isinstance(p, str) or DOC.search(p.replace('\\', '/')) or not isinstance(d, str):
            continue
        h = HUNK.search(d)
        if h and CHANGE.search(d, h.end()):
            out[p] = d
    return out


def evidence_hash(row):
    return hashlib.sha256(json.dumps({'readme_base': row.get('readme_base'), 'files_patch': usable(row)}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def records(source, manifest, wanted):
    # Stream only requested IDs. First unique raw record matches inventory policy.
    meta = manifest.set_index('case_id')
    wanted = set(wanted)
    found = set()
    if not wanted:
        return
    for y, r in raw_iter(source):
        k = key(r['repo_name'], r['pr_number'])
        if k not in wanted or k in found:
            continue
        require(int(meta.loc[k, 'label']) == y, 'Label mismatch '+k)
        found.add(k)
        yield k, r
        if found == wanted:
            break
    require(found == wanted, f'{len(wanted-found)} source records missing')


def manifest(root): return read(Path(
    root)/'manifests/dataset_manifest.csv').query('eligible == 1').reset_index(drop=True)


def inventory(source, root):
    source, root = map(Path, (source, root))
    out = root/'results/00_dataset'
    out.mkdir(parents=True, exist_ok=True)
    files = [source] if source.is_file() else [source/n for n in RAW]
    sig = {str(p): sha(p) for p in files}
    guard(root, 'dataset', {
          'files': sig, 'recipe': 'historical eligibility/group seeds42,43; normalized identities; corrected markers later'})
    seen = {}
    dup = []
    rows = []
    languages = []
    cases = {}
    raw_counts = Counter()
    t = time.perf_counter()
    for y, r in raw_iter(source):
        raw_counts[y] += 1
        k = key(r['repo_name'], r['pr_number'])
        fp = evidence_hash(r)
        if k in seen:
            prior = seen[k]
            require(prior['label'] == y, 'Conflicting historical labels '+k)
            conflict = fp != prior['evidence_hash']
            prior['duplicate_conflict'] |= conflict
            dup.append(dict(case_id=k, label=y, evidence_conflict=conflict))
            continue
        ok, doc, patch, readme_list = f.record_eligibility(r, y)
        patches = r.get('files_patch') or {}
        old = r.get('readme_base') or ''
        old = old if isinstance(old, str) else ''
        source_p = usable(r)
        ext = Counter(LANG.get(Path(p).suffix.lower(), 'Unknown/other')
                      for p in source_p)
        a = v.row_audit(r)
        entry = dict(case_id=k, repo_name=r['repo_name'], repo_key=r['repo_name'].strip().lower(), pr_number=str(r['pr_number']), label=y, eligible=int(ok), has_base_readme=doc, has_nonreadme_patch=patch, readme_in_file_list=readme_list, evidence_hash=fp, duplicate_conflict=False, evidence_available=bool(old.strip(
        ) and source_p), readme_chars=len(old), readme_lines=len(old.splitlines()), patch_chars=sum(len(x) for x in source_p.values()), patch_files=len(source_p), nonreadme_file_count=sum(not f.README_RE.search(x) for x in patches), readme_truncated=len(old) > 12000, source_patch_capped=any(len(x) > 16000 for x in source_p.values()), **a)
        seen[k] = entry
        rows.append(entry)
        for lang, num in ext.items():
            languages.append((k, lang, num))
        if ok and len(rows) % 5000 == 0:
            print('Inventory unique records:', len(rows), flush=True)
    m = pd.DataFrame(rows)
    m.loc[m.duplicate_conflict, 'evidence_available'] = False
    m['exclusion_reason'] = ['eligible' if r.eligible else ';'.join(x for x, flag in [('missing_base_readme', not r.has_base_readme), (
        'missing_nonreadme_patch', not r.has_nonreadme_patch), ('negative_with_readme_in_file_list', r.label == 0 and r.readme_in_file_list)] if flag) for r in m.itertuples()]
    e = m[m.eligible == 1].copy()
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.15,
                random_state=42).split(e, groups=e.repo_name))
    c, d = next(GroupShuffleSplit(n_splits=1, test_size=.15/.85,
                random_state=43).split(e.iloc[a], groups=e.iloc[a].repo_name))
    e['split'] = 'train'
    e.iloc[a[d], e.columns.get_loc('split')] = 'validation'
    e.iloc[b, e.columns.get_loc('split')] = 'test'
    require(e.groupby('repo_key').split.nunique().max()
            == 1, 'Normalized repository overlap')
    m = m.merge(e[['case_id', 'split']], on='case_id',
                how='left', validate='one_to_one')
    m['split'] = m.split.fillna('excluded')
    require(m.case_id.is_unique, 'Duplicate IDs')
    require(all(g.label.nunique() == 2 for _,
            g in e.groupby('split')), 'Single-class split')
    csv(root/'manifests/dataset_manifest.csv', m)
    csv(out/'duplicate_audit.csv', pd.DataFrame(dup,
        columns=['case_id', 'label', 'evidence_conflict']))
    csv(out/'eligibility_audit.csv', m.groupby(['label', 'eligible', 'has_base_readme',
        'has_nonreadme_patch', 'readme_in_file_list']).size().rename('N').reset_index())
    stats = e.groupby(['split', 'label']).agg(
        N=('case_id', 'size'), repositories=('repo_key', 'nunique')).reset_index()
    csv(out/'split_statistics.csv', stats)
    csv(out/'split_totals.csv', e.groupby('split').agg(N=('case_id', 'size'),
        repositories=('repo_key', 'nunique'), positives=('label', 'sum')).reset_index())
    lang = pd.DataFrame(languages, columns=['case_id', 'language', 'files']).merge(
        e[['case_id', 'split']], on='case_id')
    csv(out/'language_distribution.csv',
        lang.groupby(['split', 'language']).files.sum().reset_index())
    csv(out/'evidence_availability.csv', m[m.eligible == 1].groupby(
        ['split', 'label', 'evidence_available']).size().rename('N').reset_index())
    csv(out/'length_statistics.csv', e.groupby('split')
        [['readme_chars', 'readme_lines', 'patch_chars', 'patch_files']].describe(percentiles=[.5, .9, .95]).stack(level=0).reset_index())
    cols = ['case_id', 'split', 'label'] + \
        [c for c in m if c.startswith(
            ('r1_', 'pr_', 'commit_', 'listed_', 'selected_'))]
    csv(out/'temporal_and_leakage_audit.csv', m[cols])
    dump(out/'dataset_summary.json', dict(raw_counts=dict(raw_counts), unique=len(m), duplicates=len(dup), eligible=len(e), repos=e.repo_key.nunique(), split_counts=e.split.value_counts().to_dict(), reference_counts={'train': 18990, 'validation': 4127, 'test': 3933}, seconds=time.perf_counter(
    )-t, sha256=sig, limitations=['Historical label is an edit proxy', 'Eligibility differs by label', 'Commit order is supplied, not proven chronological; base snapshot timing not independently established', 'Other documentation patches and cues may remain in R1']))
    figure(root/'figures/00_class_distribution.png', stats.pivot(index='split', columns='label',
           values='N').reset_index().rename(columns={0: 'negative', 1: 'positive'}), 'split', ['negative', 'positive'], 'PRs')
    import matplotlib.pyplot as plt
    ll = lang.groupby('language').files.sum().nlargest(15)
    ll.sort_values().plot.barh(figsize=(8, 5))
    plt.xlabel('Usable source patch files')
    plt.tight_layout()
    plt.savefig(root/'figures/00_language_distribution.png', dpi=180)
    plt.close()
    fig, ax = plt.subplots()
    for field in ['readme_chars', 'patch_chars']:
        x = np.sort(e[field].to_numpy())
        ax.plot(np.log10(1+x), np.arange(1, len(x)+1)/len(x), label=field)
    ax.set_xlabel('log10(1 + characters)')
    ax.set_ylabel('Empirical CDF')
    ax.legend()
    fig.tight_layout()
    fig.savefig(root/'figures/00_evidence_lengths.png', dpi=180)
    plt.close(fig)
    print(stats.to_string(index=False))
    return m


def token_audit(source, root):
    # Actual tokenizer lengths, not character-to-token estimates. Limit to a deterministic
    # 300 per split for raw text length; exact packed lengths recorded in RQ1/RQ2.
    from transformers import AutoTokenizer
    m = manifest(root)
    u = AutoTokenizer.from_pretrained(UNIX, revision=UNIX_REV)
    q = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV)
    sel = m.groupby('split', group_keys=False).sample(
        n=min(300, m.groupby('split').size().min()), random_state=42)
    rows = []
    for k, r in records(source, m, sel.case_id):
        old = r.get('readme_base') or ''
        p = '\n'.join(usable(r).values())
        row = {'case_id': k}
        for name, tok in [('unix', u), ('qwen', q)]:
            for field, text in [('readme', old), ('patch', p)]:
                # Full lengths for normal-size inputs; cap pathological records and flag.
                cap = 250000
                row[f'{name}_{field}_tokens'] = len(tok.encode(
                    text[:cap], add_special_tokens=False, verbose=False))
                row[f'{field}_char_capped'] = len(text) > cap
        rows.append(row)
    d = pd.DataFrame(rows).merge(
        sel[['case_id', 'split', 'label']], on='case_id')
    csv(Path(root)/'results/00_dataset/token_length_sample.csv', d)
    return d


def examples(source, root):
    from .rules import audit_record
    m = manifest(root)
    dev = m.query("split != 'test'")
    wanted = dev.sample(frac=1, random_state=42)
    selected = {}
    seen = set()
    labels = m.set_index("case_id").label.to_dict()
    for k, r in records(source, m, wanted.case_id):
        y = int(labels[k])
        a = audit_record(r)
        rs = a['rules']
        types = {x['change'] for x in rs}
        typestr = ''
        if y == 1 and a['has_old_match'] and any('declaration' in x or x == 'possible_rename' for x in types):
            typestr = 'declaration_change'
        elif any('config' in x for x in types):
            typestr = 'configuration_change'
        elif y == 0 and not rs and usable(r):
            typestr = 'internal_change_candidate'
        elif y == 1 and not usable(r):
            typestr = 'ambiguous_missing_evidence'
        if typestr and typestr not in selected:
            selected[typestr] = dict(case_id=k, label=y, title=r.get('pr_title'), readme=(r.get('readme_base') or '')[:10000], patches={
                                     p: d[:6000] for p, d in list(usable(r).items())[:3]}, rules=rs[:10], note='Illustrative candidate; human interpretation required')
        if len(selected) == 4:
            break
    dump(Path(root)/'results/00_dataset/representative_cases.json', selected)
    return selected


def verify_source(source, root):
    source = Path(source)
    root = Path(root)
    p = root/'manifests/dataset_identity.json'
    require(p.exists(), 'Run notebook 00 first')
    expected = json.loads(p.read_text())['files']
    files = [source] if source.is_file() else [source/n for n in RAW]
    current = {str(f): sha(f) for f in files}
    require(current == expected, 'Raw input files differ from initial inventory')
    return True
