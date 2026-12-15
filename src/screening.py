"""RQ1: matched classical representations and joint UniXcoder adaptation."""
from .common import *
from . import data, features as f
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from scipy.sparse import csr_matrix, hstack
import joblib
import gc
import random
TEXT_KEYS = ('pr_text', 'code_text', 'readme', 'removed', 'added')


def make_frame(source, m):
    rows = []
    for k, r in data.records(source, m, m.case_id):
        readme = r['readme_base'][:12000]
        old, new = f.extract_diff_sides(r)
        pr = f.pr_text(r)
        code = f.extract_code(r)
        a, b, c = f.features_from_text(old, new, readme)
        patch, _, _ = f.patch_feature_record(r)
        rows.append(dict(case_id=k, pr_text=pr, code_text=code, readme=readme, removed=old, added=new,
                    readme_relevant=f.select_evidence_section(readme, pr+' '+code), numeric=a+b+c+patch))
    return m[['case_id', 'repo_key', 'label', 'split']].merge(pd.DataFrame(rows), on='case_id', validate='one_to_one')


def vectorizers(frame):
    tr = frame.split.eq('train')
    kwargs = dict(sublinear_tf=True, dtype=np.float32)
    a = TfidfVectorizer(ngram_range=(1, 2), min_df=4,
                        max_df=.99, max_features=25000, **kwargs)
    b = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',
                        min_df=5, max_features=20000, **kwargs)
    c = TfidfVectorizer(ngram_range=(1, 2), min_df=4,
                        max_features=20000, **kwargs)
    d = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b',
                        min_df=5, max_features=20000, **kwargs)
    for k, v in zip(TEXT_KEYS[:3], [a, b, c]):
        v.fit(frame.loc[tr, k])
    d.fit([x for k in TEXT_KEYS for x in frame.loc[tr, k]])
    return [a, b, c, d]


def matrices(frame, vs):
    a, b, c, d = vs
    X = hstack([v.transform(frame[k])
               for k, v in zip(TEXT_KEYS[:3], [a, b, c])], format='csr')
    s = {k: d.transform(frame[k]) for k in TEXT_KEYS}
    pairs = [('pr_text', 'readme'), ('code_text', 'readme'), ('pr_text',
                                                              'code_text'), ('removed', 'readme'), ('added', 'readme')]
    sim = np.column_stack([f.cosine_rowwise(s[i], s[j]) for i, j in pairs])
    sim = np.column_stack([sim, sim[:, 3]-sim[:, 4]])
    num = np.asarray(frame.numeric.tolist(), dtype=np.float32)
    markers = np.asarray([f.marker_values(x, y)
                         for x, y in zip(frame.readme, sim)], dtype=np.float32)
    N = np.column_stack([num[:, :17], sim, num[:, 17:], markers])
    require(N.shape == (len(frame), 80) and np.isfinite(
        N).all(), 'Invalid expert matrix')
    return X, N


def train_classical(source, root):
    root = Path(root)
    out = root/'results/01_screening'
    out.mkdir(parents=True, exist_ok=True)
    modeldir = root/'models/r1'
    modeldir.mkdir(parents=True, exist_ok=True)
    m = data.manifest(root)
    m = m[m.split != 'test']
    guard(root, 'r1', {'manifest': sha(root/'manifests/dataset_manifest.csv'),
          'config': 'r1 corrected marker v1; 75:25; fixed rank16'})
    t = time.perf_counter()
    frame = make_frame(source, m)
    vs = vectorizers(frame)
    X, N = matrices(frame, vs)
    tr = frame.split.eq('train').to_numpy()
    va = ~tr
    y = frame.label.to_numpy()
    sc = StandardScaler().fit(N[tr])
    Z = csr_matrix(sc.transform(N).astype(np.float32))
    names = f.NAMES
    si = [names.index(n) for n in f.SIM_NAMES]
    models = {'tfidf': (True, si), 'expert': (False, list(
        range(80))), 'classical': (True, list(range(80)))}
    for group, ns in f.FAMILIES.items():
        models['without_'+group] = (True, [i for i,
                                    n in enumerate(names) if n not in ns])
    # Similarity-derived marker is an additional dependency: remove it in the cosine ablation.
    models['without_similarity'] = (True, [i for i, n in enumerate(
        names) if n not in f.SIM_NAMES+['abs_diff_cosine']])
    pred = frame.loc[va, ['case_id', 'repo_key', 'label']].copy()
    metrics = []
    audit = []
    for name, (text, ix) in models.items():
        xx = hstack([X, Z[:, ix]], format='csr') if text else Z[:, ix]
        t0 = time.perf_counter()
        lr = LogisticRegression(
            C=1, solver='liblinear', max_iter=1000, random_state=42).fit(xx[tr], y[tr])
        train_sec = time.perf_counter()-t0
        t0 = time.perf_counter()
        p = lr.predict_proba(xx[va])[:, 1]
        pred[name] = p
        metrics.append(dict(
            model=name, **ranking(y[va], p), fit_seconds=train_sec, score_seconds=time.perf_counter()-t0))
        print(name, metrics[-1]['auc'], flush=True)
        if name in ('tfidf', 'expert', 'classical'):
            joblib.dump(dict(vectorizers=vs, scaler=sc, model=lr, include_text=text,
                        indices=ix, names=names), modeldir/(name+'.joblib'), compress=3)
    for group, ns in f.FAMILIES.items():
        for n in ns:
            j = names.index(n)
            audit.append(dict(feature=n, family=group, foundation='CoCC-inspired code/comment/relationship taxonomy; lexical similarities are original baseline' if group != 'similarity' else 'TF-IDF baseline; CoCC-inspired relationship perspective', input='original README' if group in (
                'readme', 'marker') else 'non-README patch excerpts and/or original README', definition=feature_definition(n), limitation='Patch/lexical proxy, not AST or verified API', train_nonzero=int(np.count_nonzero(N[tr, j])), train_std=float(N[tr, j].std())))
    csv(out/'feature_dictionary.csv', pd.DataFrame(audit))
    csv(out/'classical_metrics.csv', pd.DataFrame(metrics))
    csv(out/'classical_predictions.csv', pred)
    dump(out/'feature_quality.json', {'shape': list(N.shape), 'finite': True, 'feature_preparation_and_training_seconds': time.perf_counter(
    )-t, 'marker_test': f.marker_values('TODO fixme Version bug', [0]*6) == [1, 1, 1, 1, 0]})
    return pd.DataFrame(metrics)


def feature_definition(n):
    # Explicit names and equations from the selected implementation, not paper's original dimensions.
    if n.startswith(('added_', 'removed_')) and n.endswith('_lines'):
        return 'log1p count of matching added/removed patch lines by statement regex'
    if n.startswith('paired_add_remove_'):
        return 'log1p min(added category count, removed category count)'
    if n.startswith('cos_'):
        return 'row-wise cosine of shared train-only L2 TF-IDF vectors for named artifacts'
    if n == 'removed_minus_added_similarity':
        return 'cos(removed,README) minus cos(added,README)'
    if n == 'abs_diff_cosine':
        return 'absolute removed-minus-added cosine'
    if n.startswith('has_'):
        return 'case-insensitive exact word marker in original README'
    if 'jaccard' in n:
        return 'intersection/union of unique code and README tokens; signed/absolute old-new difference as named'
    if 'overlap' in n:
        return 'intersection / code vocabulary size; signed/absolute old-new difference as named'
    if 'common_token' in n:
        return 'difference of old/new shared token counts divided by README unique-token count; absolute if named'
    if n in ('net_changed_ratio', 'diff_token_net_ratio'):
        return '(added−removed)/max(1,added+removed)'
    if n in ('candidate_method_rename', 'candidate_parameter_change'):
        return 'regex declaration signature candidate: disjoint names / same-name changed parameters'
    if n in ('new_control_flow_term', 'old_control_flow_term'):
        return 'binary control-flow keyword match'
    if n in ('readme_todo', 'readme_setup_terms', 'readme_version_terms', 'source_patch_available'):
        return 'binary marker / source extension presence'
    return 'log1p count/length of named artifact quantity (see features.py for exact formula)'


def classical_predict(frame, root, method='classical'):
    b = joblib.load(Path(root)/'models/r1'/f'{method}.joblib')
    X, N = matrices(frame, b['vectorizers'])
    Z = csr_matrix(b['scaler'].transform(
        N).astype(np.float32))[:, b['indices']]
    return b['model'].predict_proba(hstack([X, Z], format='csr') if b['include_text'] else Z)[:, 1]

# Torch/Transformers imported lazily in GPU cells.


def tokenize(frame, tok, mode):
    mode_id = tok.convert_tokens_to_ids('<encoder-only>')
    require(mode_id != tok.unk_token_id, 'Missing encoder-only token')
    out = np.full((len(frame), 256), tok.pad_token_id, dtype=np.int32)
    for i, r in enumerate(frame.itertuples()):
        specs = [('PR: ', r.pr_text, 55), ('CODE DIFF: ', r.code_text, 95)]
        if mode == 'joint':
            specs.append(('README: ', r.readme_relevant, 102))
        seq = [tok.cls_token_id, mode_id, tok.sep_token_id]
        for pre, text, cap in specs:
            seq += tok.encode(pre+text, add_special_tokens=False,
                              truncation=True, max_length=cap)
        seq += [tok.sep_token_id]
        require(len(seq) <= 256, 'Token budget exceeded')
        out[i, :len(seq)] = seq
    return out


def unix_model(rank, pad, adapter=None):
    import torch
    from torch import nn
    from transformers import AutoModel
    from peft import LoraConfig, get_peft_model, PeftModel
    base = AutoModel.from_pretrained(UNIX, revision=UNIX_REV)
    if rank:
        base = PeftModel.from_pretrained(base, str(adapter), is_trainable=False) if adapter else get_peft_model(
            base, LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=.1, target_modules=['query', 'value'], bias='none'))
    else:
        for p in base.parameters():
            p.requires_grad_(False)

    class Model(nn.Module):
        def __init__(self): super().__init__(
        ); self.base = base; self.head = nn.Linear(base.config.hidden_size, 1)

        def forward(self, x):
            mask = x.ne(pad)
            if not rank:
                self.base.eval()
                with torch.no_grad():
                    h = self.base(
                        input_ids=x, attention_mask=mask.long()).last_hidden_state
            else:
                h = self.base(
                    input_ids=x, attention_mask=mask.long()).last_hidden_state
            return self.head((h.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1, keepdim=True).clamp(min=1)).squeeze(-1)
    return Model().cuda()


def unix_scores(model, arr, batch=12):
    import torch
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(arr), batch):
            x = torch.as_tensor(
                arr[i:i+batch], device='cuda', dtype=torch.long)
            with torch.autocast('cuda', dtype=torch.float16):
                z = model(x)
            out.extend(torch.sigmoid(z.float()).cpu().numpy())
    return np.asarray(out)


def train_semantic(source, root):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoTokenizer, set_seed
    root = Path(root)
    out = root/'results/01_screening'
    dump(out/'semantic_configuration.json', dict(model=UNIX, revision=UNIX_REV, seed=42, max_epochs=3, batch=4, eval_batch=12, grad_accum=4,
         lr=.0001, weight_decay=.01, early_stop_patience=2, inner_seed=207, inner_fraction=.12, token_caps=[55, 95, 102], rank_list=[0, 8, 16, 32]))
    m = data.manifest(root).query("split != 'test'")
    frame = make_frame(source, m)
    tok = AutoTokenizer.from_pretrained(UNIX, revision=UNIX_REV, use_fast=True)
    arrs = {mode: tokenize(frame, tok, mode)
            for mode in ('joint', 'code_only')}
    token_stats = []
    for mode, arr in arrs.items():
        for split in ('train', 'validation'):
            lens = (arr[frame.split.eq(split)] != tok.pad_token_id).sum(1)
            token_stats.append(dict(mode=mode, split=split, N=len(lens), mean=float(lens.mean()), median=float(
                np.median(lens)), p95=float(np.percentile(lens, 95)), at_limit=float((lens == 256).mean())))
    csv(out/'semantic_token_stats.csv', pd.DataFrame(token_stats))
    y = frame.label.to_numpy()
    tr = np.flatnonzero(frame.split.eq('train'))
    va = np.flatnonzero(frame.split.eq('validation'))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.12,
                random_state=207).split(tr, groups=frame.repo_key.iloc[tr]))
    fit, stop = tr[a], tr[b]
    require(len(set(frame.repo_key.iloc[fit]) & set(
        frame.repo_key.iloc[stop])) == 0, 'Inner split overlap')
    csv(out/'inner_split.csv', pd.DataFrame({'case_id': frame.case_id.iloc[np.r_[
        fit, stop]], 'role': ['fit']*len(fit)+['stop']*len(stop)}))
    pred = frame.iloc[va][['case_id', 'repo_key', 'label']].copy()
    metrics = []
    for name, rank, mode in [('frozen_joint', 0, 'joint'), ('code_only_r16', 16, 'code_only'), ('joint_r8', 8, 'joint'), ('joint_r16', 16, 'joint'), ('joint_r32', 32, 'joint')]:
        rd = root/'models/r1'/name
        rd.mkdir(parents=True, exist_ok=True)
        done = rd/'done.json'
        arr = arrs[mode]
        if done.exists():
            d = read(rd/'predictions.csv')
            require(set(d.case_id) == set(pred.case_id), 'Resume IDs mismatch')
            pred[name] = pred.case_id.map(d.set_index('case_id').score)
            metrics.append(json.loads(done.read_text()))
            continue
        set_seed(42)
        model = unix_model(rank, tok.pad_token_id)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01)
        scaler = torch.amp.GradScaler('cuda')
        best = -1.
        history = []
        bad = 0
        trainable = sum(p.numel() for p in params)
        total = sum(p.numel() for p in model.parameters())
        start = time.perf_counter()
        ds = TensorDataset(torch.tensor(arr[fit], dtype=torch.long), torch.tensor(
            y[fit], dtype=torch.float32))
        dl = DataLoader(ds, batch_size=4, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
        resume = rd/'last_epoch.pt'
        first = 0
        if resume.exists():
            state = torch.load(resume, map_location='cpu', weights_only=False)
            model.load_state_dict(state['trainable'], strict=False)
            opt.load_state_dict(state['optimizer'])
            scaler.load_state_dict(state['scaler'])
            history = state['history']
            best = state['best']
            bad = state['bad']
            first = state['epoch']
            dl.generator.set_state(state['loader_rng'])
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state(state['cuda_rng'])
        for ep in range(first, 3) if bad < 2 else []:
            model.train()
            opt.zero_grad(set_to_none=True)
            losses = []
            t0 = time.perf_counter()
            for j, (x, l) in enumerate(dl):
                x = x.cuda()
                l = l.cuda()
                den = min(4, len(dl)-(j//4)*4)
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = F.binary_cross_entropy_with_logits(
                        model(x).float(), l)
                scaler.scale(loss/den).backward()
                losses.append(float(loss.detach()))
                if (j+1) % 4 == 0 or j+1 == len(dl):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
            p = unix_scores(model, arr[stop])
            ap = average_precision_score(y[stop], p)
            history.append(dict(epoch=ep+1, loss=np.mean(losses), stop_ap=ap,
                           stop_auc=roc_auc_score(y[stop], p), seconds=time.perf_counter()-t0))
            print(name, history[-1], flush=True)
            if ap > best+1e-4:
                best = ap
                bad = 0
                if rank:
                    model.base.save_pretrained(
                        rd/'best_adapter', safe_serialization=True)
                torch.save(model.head.state_dict(), rd/'best_head.pt')
            else:
                bad += 1
            keys = {n for n, p in model.named_parameters() if p.requires_grad}
            state = {k: v.detach().cpu()
                     for k, v in model.state_dict().items() if k in keys}
            tmp = resume.with_suffix('.tmp')
            torch.save(dict(trainable=state, optimizer=opt.state_dict(), scaler=scaler.state_dict(), history=history, best=best, bad=bad,
                       epoch=ep+1, loader_rng=dl.generator.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), tmp)
            tmp.replace(resume)
            if bad >= 2:
                break
        del model, opt, scaler
        gc.collect()
        torch.cuda.empty_cache()
        model = unix_model(rank, tok.pad_token_id, rd /
                           'best_adapter' if rank else None)
        model.head.load_state_dict(torch.load(
            rd/'best_head.pt', map_location='cpu', weights_only=True))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = unix_scores(model, arr[va])
        torch.cuda.synchronize()
        metric = dict(model=name, rank=rank, trainable_params=trainable, total_params=total, training_seconds=sum(
            x['seconds'] for x in history), score_seconds=time.perf_counter()-t0, **ranking(y[va], p))
        pred[name] = p
        csv(rd/'predictions.csv',
            pd.DataFrame({'case_id': pred.case_id, 'score': p}))
        csv(rd/'history.csv', pd.DataFrame(history))
        dump(done, metric)
        metrics.append(metric)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    csv(out/'semantic_predictions.csv', pred)
    csv(out/'semantic_metrics.csv', pd.DataFrame(metrics))
    return pd.DataFrame(metrics)


def finalize_r1(root):
    root = Path(root)
    out = root/'results/01_screening'
    d = read(out/'classical_predictions.csv').merge(read(out/'semantic_predictions.csv'),
                                                    on=['case_id', 'repo_key', 'label'], validate='one_to_one')
    d['hybrid'] = .75*d.classical+.25*d.joint_r16
    csv(out/'development_predictions.csv', d)
    cols = ['tfidf', 'expert', 'classical', 'frozen_joint',
            'code_only_r16', 'joint_r8', 'joint_r16', 'joint_r32', 'hybrid']
    metrics = pd.DataFrame(
        [dict(model=c, **ranking(d.label, d[c])) for c in cols])
    csv(out/'final_model_metrics.csv', metrics)
    figure(root/'figures/01_r1_models.png', metrics, 'model', ['auc', 'ap'])
    s = pd.DataFrame([dict(classical_weight=w, **ranking(d.label, w *
                     d.classical+(1-w)*d.joint_r16)) for w in np.linspace(0, 1, 21)])
    csv(out/'fusion_sensitivity.csv', s)
    boot = []
    for a, b in [('tfidf', 'classical'), ('frozen_joint', 'joint_r16'), ('code_only_r16', 'joint_r16'), ('classical', 'hybrid'), ('tfidf', 'hybrid')]:
        boot += paired_rank(d, a, b)
    csv(out/'repository_bootstrap.csv', pd.DataFrame(boot))
    rankdf = d[['case_id', 'repo_key', 'label',
                'classical', 'joint_r16', 'hybrid']].copy()
    rankdf['classical_rank'] = rankdf.classical.rank(
        method='first', ascending=False)
    rankdf['semantic_rank'] = rankdf.joint_r16.rank(
        method='first', ascending=False)
    rankdf['rank_delta'] = rankdf.classical_rank-rankdf.semantic_rank
    csv(out/'prediction_complementarity.csv', rankdf)
    curves = []
    for c in cols:
        order = d.sort_values(c, ascending=False,
                              kind='stable').label.to_numpy()
        cum = np.r_[0, np.cumsum(order)]/order.sum()
        curves += [dict(model=c, budget=b, recall=cum[int(np.ceil(b*len(d)))])
                   for b in np.linspace(0, 1, 101)]
    csv(out/'cumulative_recall.csv', pd.DataFrame(curves))
    import matplotlib.pyplot as plt
    for name, g in pd.DataFrame(curves).groupby('model'):
        if name in ['tfidf', 'classical', 'joint_r16', 'hybrid']:
            plt.plot(g.budget, g.recall, label=name)
    plt.legend()
    plt.xlabel('Review fraction')
    plt.ylabel('Recall')
    plt.tight_layout()
    plt.savefig(root/'figures/01_cumulative_recall.png', dpi=180)
    plt.close()
    dump(out/'frozen_screening_config.json', {'weight_classical': .75, 'weight_semantic': .25, 'rank': 16,
         'marker_corrected': True, 'model_revision': UNIX_REV, 'manifest_sha': sha(root/'manifests/dataset_manifest.csv')})
    return metrics


def predict_r1(source, root, m):
    import torch
    from transformers import AutoTokenizer
    t = time.perf_counter()
    frame = make_frame(source, m)
    c = classical_predict(frame, root)
    tok = AutoTokenizer.from_pretrained(UNIX, revision=UNIX_REV)
    arr = tokenize(frame, tok, 'joint')
    rd = Path(root)/'models/r1/joint_r16'
    model = unix_model(16, tok.pad_token_id, rd/'best_adapter')
    model.head.load_state_dict(torch.load(
        rd/'best_head.pt', map_location='cpu', weights_only=True))
    p = unix_scores(model, arr)
    torch.cuda.synchronize()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    d = frame[['case_id', 'repo_key', 'label']].copy()
    d['classical'] = c
    d['joint_r16'] = p
    d['r1_score'] = .75*c+.25*p
    return d, time.perf_counter()-t
