"""Shared reproducibility helpers. All paths are within a new research root."""
import json
import hashlib
import os
import sys
import time
import zipfile
import platform
import importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
SEED = 42
UNIX = 'microsoft/unixcoder-base'
UNIX_REV = '5604afdc964f6c53782a6813140ade5216b99006'
QWEN = 'Qwen/Qwen2.5-Coder-1.5B-Instruct'
QWEN_REV = '2e1fd397ee46e1388853d2af2c993145b0f1098a'
RAW = ('prepared-data-augmented.jsonl',
       'negative-prepared-data-augmented.jsonl')


def require(x, msg):
    if not x:
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def dump(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                 default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    t.replace(p)


def csv(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix+'.tmp')
    d.to_csv(t, index=False)
    t.replace(p)


def read(p): return pd.read_csv(
    p, dtype={'case_id': str, 'repo_name': str, 'repo_key': str, 'pr_number': str})


def jsonl(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix+'.tmp')
    with t.open('w', encoding='utf8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=lambda x: x.item(
            ) if isinstance(x, np.generic) else str(x))+'\n')
    t.replace(p)


def load_jsonl(p):
    with Path(p).open(encoding='utf8') as f:
        for l in f:
            if l.strip():
                yield json.loads(l)


def key(repo, pr): return str(repo).strip().lower()+'#'+str(int(pr))


def env():
    versions = {}
    for x in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes', 'sentence-transformers', 'tokenizers', 'huggingface-hub'):
        try:
            versions[x] = md.version(x)
        except md.PackageNotFoundError:
            pass
    d = {'python': sys.version, 'platform': platform.platform(),
         'packages': versions}
    try:
        import torch
        d.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(
            0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    return d


def guard(root, name, identity):
    p = Path(root)/'manifests'/f'{name}_identity.json'
    identity = json.loads(json.dumps(identity, default=str))
    if p.exists():
        require(json.loads(p.read_text()) == identity,
                f'{name} identity changed; use a new research root rather than mixing outputs')
    else:
        dump(p, identity)


def ranking(y, s):
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    require(len(y) > 0 and len(np.unique(y)) == 2 and np.isfinite(
        s).all(), 'Ranking requires two classes and finite scores')
    o = np.argsort(-s, kind='stable')
    return dict(N=len(y), positives=int(y.sum()), auc=roc_auc_score(y, s), ap=average_precision_score(y, s), recall_at_20=y[o[:int(np.ceil(.2*len(y)))]].sum()/y.sum(), recall_at_50=y[o[:int(np.ceil(.5*len(y)))]].sum()/y.sum())


def counts(y, k):
    y = np.asarray(y, int)
    k = np.asarray(k, bool)
    tp = int(sum(k & (y == 1)))
    fp = int(sum(k & (y == 0)))
    p = int(sum(y))
    n = len(y)-p
    return dict(N=len(y), TP=tp, FP=fp, FN=p-tp, TN=n-fp, recall=tp/p if p else np.nan, precision=tp/(tp+fp) if tp+fp else 0., FPR=fp/n if n else np.nan)


def paired_rank(d, a, b, n=2000):
    groups = [g.index.to_numpy()
              for _, g in d.reset_index(drop=True).groupby('repo_key')]
    rng = np.random.default_rng(42)
    y = d.label.to_numpy()
    x = d[a].to_numpy()
    z = d[b].to_numpy()
    v = []
    for _ in range(n):
        ix = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))])
        yy = y[ix]
        if np.unique(yy).size < 2:
            continue
        v.append([roc_auc_score(yy, z[ix])-roc_auc_score(yy, x[ix]),
                 average_precision_score(yy, z[ix])-average_precision_score(yy, x[ix])])
    q = np.percentile(v, [2.5, 97.5], axis=0)
    return [{'base': a, 'method': b, 'metric': m, 'delta': ranking(y, z)[m]-ranking(y, x)[m], 'low': q[0, i], 'high': q[1, i], 'replicates': len(v)} for i, m in enumerate(['auc', 'ap'])]


def figure(p, df, x, ys, ylabel=None):
    import matplotlib.pyplot as plt
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    ax = df.set_index(x)[ys].plot(kind='bar', figsize=(max(6, len(df)*.65), 4))
    ax.set_ylabel(ylabel or 'Score')
    ax.figure.tight_layout()
    ax.figure.savefig(p, dpi=180)
    plt.close(ax.figure)


def archive(root, name, include=('results', 'manifests', 'figures', 'src', 'notebooks', 'tests'), extra=()):
    root = Path(root)
    p = root/name
    t = p.with_suffix('.tmp')
    with zipfile.ZipFile(t, 'w', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for folder in include:
            for f in sorted((root/folder).rglob('*')):
                if f.is_file() and '__pycache__' not in f.parts and not f.name.endswith(('.tmp', '.zip')):
                    z.write(f, f.relative_to(root))
        for f in extra:
            f = Path(f)
            if f.is_file():
                z.write(f, f.relative_to(root))
    t.replace(p)
    return p


def stage_zip(root, stage, extra=()):
    root = Path(root)
    name = f'{stage}_Results.zip'
    p = root/name
    tmp = p.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        paths = list((root/'results'/stage).rglob('*'))+list((root /
                                                              'manifests').glob('*'))+list((root/'figures').glob(stage[:2]+'*'))
        paths.extend(root/x for x in extra)
        for f in paths:
            if f.is_file() and not f.name.endswith('.tmp'):
                z.write(f, f.relative_to(root))
    tmp.replace(p)
    return p
