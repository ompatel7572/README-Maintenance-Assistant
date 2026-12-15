"""Inference-only wrappers around unchanged archived research modules."""
from pathlib import Path
import json
import math
import time
import threading
import warnings
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import csr_matrix, hstack
from src import common, features as f, screening as s, data, policy, verifier as v
ROOT = Path(__file__).resolve().parent
NOTICE = 'Predicts historical README maintenance patterns, not verified documentation drift. Scores are not calibrated probabilities of actual maintenance need.'
POLICIES = json.loads(
    (ROOT/'results/03_cascade/frozen_policy.json').read_text())['policies']
CPU_POLICY = json.loads((ROOT/'cpu_policy.json').read_text())


def normalize(rec):
    # Allowlist only prediction fields, never historical labels, README edit targets or anchors.
    if not isinstance(rec, dict):
        raise ValueError('Expected a PR object')
    out = {k: rec.get(k) for k in ('repo_name', 'pr_number', 'pr_title',
                                   'pr_description', 'readme_base', 'files_patch', 'files_changed', 'provenance')}
    if not isinstance(out['repo_name'], str) or not out['repo_name'].strip():
        raise ValueError('repo_name required')
    try:
        if isinstance(out['pr_number'], bool) or int(out['pr_number']) < 1:
            raise ValueError()
        out['pr_number'] = int(out['pr_number'])
    except (ValueError, TypeError, OverflowError):
        raise ValueError('Positive integer pr_number required')
    if not isinstance(out['readme_base'], str) or not out['readme_base'].strip():
        raise ValueError('Nonempty original README required')
    if not isinstance(out['files_patch'], dict) or not all(isinstance(k, str) and isinstance(x, str) for k, x in out['files_patch'].items()):
        raise ValueError('files_patch must map paths to diff strings')
    if len(out['readme_base']) > 1_000_000 or sum(map(len, out['files_patch'].values())) > 5_000_000 or len(out['files_patch']) > 3000:
        raise ValueError('Input exceeds demo safety limits')
    if not f.record_eligibility(out, 1)[2]:
        raise ValueError('At least one non-README patch required')
    # Do not apply the label-dependent negative training filter to unseen PRs.
    return out


def frame_for(rows):
    records = []
    for r in rows:
        old, new = f.extract_diff_sides(r)
        readme = r['readme_base'][:12000]
        pr = f.pr_text(r)
        code = f.extract_code(r)
        a, b, c = f.features_from_text(old, new, readme)
        patch, _, _ = f.patch_feature_record(r)
        records.append(dict(case_id=common.key(r['repo_name'], r['pr_number']), pr_text=pr, code_text=code, readme=readme,
                       removed=old, added=new, readme_relevant=f.select_evidence_section(readme, pr+' '+code), numeric=a+b+c+patch))
    return pd.DataFrame(records)


class Engine:
    def __init__(self, gpu=False):
        self.gpu = gpu
        self.lock = threading.RLock()
        self.unix = None
        self.qwen = None
        self.bge = None
        receipt = json.loads(
            (ROOT/'results/03_cascade/frozen_policy.json').read_text())
        # The archived receipt is unchanged. Four historical documentation files
        # are intentionally not distributed; every other recorded artifact is required.
        omitted_docs = {
            'PROTOCOL.md', 'IMPLEMENTATION_DECISIONS.md',
            'models/r1/joint_r16/best_adapter/README.md',
            'models/verification/s1/best_adapter/README.md',
        }
        import hashlib
        for name, digest in receipt['source_and_model_hashes'].items():
            p = ROOT / name
            if not p.is_file():
                if name in omitted_docs:
                    continue
                raise RuntimeError('Missing frozen artifact: ' + name)
            if common.sha(p) == digest:
                continue
            # Permit only equivalent CRLF/LF serialization of source/text files.
            # Binary model weights always require an exact byte-level match.
            if p.suffix in {'.py', '.txt', '.json', '.csv', '.md'}:
                raw = p.read_bytes().replace(b'\r\n', b'\n')
                if any(hashlib.sha256(b).hexdigest() == digest
                       for b in (raw, raw.replace(b'\n', b'\r\n'))):
                    continue
            if name.startswith('src/') and p.suffix == '.py':
                warnings.warn(
                    'Research source differs from the archived version: ' + name,
                    RuntimeWarning, stacklevel=2,
                )
                continue
            raise RuntimeError('Artifact integrity failure: ' + name)
        # Only deserialize the bundled, trusted, checksum-checked fitted model.
        self.bundle = joblib.load(ROOT/'models/r1/classical.joblib')
        if gpu:
            import torch
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    'Full service requires CUDA with BF16 support (e.g. NVIDIA L4).')

    def classical(self, frame):
        b = self.bundle
        X, N = s.matrices(frame, b['vectorizers'])
        Z = csr_matrix(b['scaler'].transform(
            N).astype(np.float32))[:, b['indices']]
        return b['model'].predict_proba(hstack([X, Z], format='csr') if b['include_text'] else Z)[:, 1]

    def semantic(self, frame):
        import torch
        from transformers import AutoTokenizer
        if self.unix is None:
            self.utok = AutoTokenizer.from_pretrained(
                common.UNIX, revision=common.UNIX_REV)
            rd = ROOT/'models/r1/joint_r16'
            self.unix = s.unix_model(
                16, self.utok.pad_token_id, rd/'best_adapter')
            self.unix.head.load_state_dict(torch.load(
                rd/'best_head.pt', map_location='cpu', weights_only=True))
        return s.unix_scores(self.unix, s.tokenize(frame, self.utok, 'joint'))

    def verify(self, items):
        from transformers import AutoTokenizer
        if self.bge is None:
            self.bge = v.encoder()
            self.vtok = AutoTokenizer.from_pretrained(
                common.QWEN, revision=common.QWEN_REV)
        contexts = []
        details = {}
        for offset in range(0, len(items), 16):
            block = []
            for k, r in items[offset:offset+16]:
                rr = v.rules.audit_record(r, match_readme=False)['rules']
                q = v.r.structured_query(rr, v.CFG)
                block.append((k, r, rr, q))
                details[k] = {
                    'candidate_rules': rr, 'retrieval_mode': 'structured' if q else 'raw_fallback'}
            ctx, _ = v.operational_context_block(block, self.bge, self.vtok)
            contexts.extend(ctx)
        if self.qwen is None:
            self.qwen, self.qtok = v.load_qwen(ROOT, 's1')
        scores, _ = v.score_rows(self.qwen, self.qtok,
                                 contexts, 'structured_ids')
        for x, score in zip(contexts, scores):
            details[x['case_id']].update(verifier_score=float(
                score), retrieved_sections=x['structured_sections'], input_tokens=len(x['structured_ids']))
        return details

    def predict(self, records, mode):
        with self.lock:
            return self._predict(records, mode)

    def _predict(self, records, mode):
        start = time.perf_counter()
        rows = [normalize(r) for r in records]
        if not rows or len(rows) > 1000:
            raise ValueError('Provide 1–1000 PRs per request')
        if mode not in ('cpu', 'hybrid', 'selective', 'deep'):
            raise ValueError('Unknown mode')
        if mode != 'cpu' and not self.gpu:
            raise ValueError('GPU service required')
        if mode == 'deep' and len(rows) != 1:
            raise ValueError('Deep inspection requires exactly one PR')
        frame = frame_for(rows)
        ids = frame.case_id.tolist()
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate PR identities in batch')
        c = self.classical(frame)
        h = None
        sem = None
        available = np.array([bool(data.usable(r)) for r in rows])
        rt = np.zeros(len(rows), bool)
        if mode == 'cpu':
            scores = c
            threshold = CPU_POLICY['threshold']
            gate = c >= threshold
        else:
            sem = self.semantic(frame)
            h = .75*c+.25*sem
            scores = h
            config = POLICIES['r1' if mode == 'hybrid' else 'proposed']
            threshold = config['t1']
            gate = h >= threshold
            if mode == 'selective':
                rt = policy.route(pd.DataFrame(
                    {'case_id': ids, 'r1_score': h, 'evidence_available': available}), gate, config['budget'], config['route'], config['seed'])
            elif mode == 'deep':
                rt = gate & available
        evidence = self.verify([(k, r) for k, r, selected in zip(
            ids, rows, rt) if selected]) if rt.any() else {}
        results = []
        for i, (k, r) in enumerate(zip(ids, rows)):
            ev = evidence.get(k, {})
            keep = bool(gate[i])
            reason = 'below_screening_threshold' if not keep else 'screening_alert_retained'
            if rt[i]:
                keep = ev['verifier_score'] >= POLICIES['proposed']['t3']
                reason = 'verified_retained' if keep else 'verified_rejected'
            elif mode in ('selective', 'deep') and gate[i]:
                reason = 'missing_verification_evidence' if not available[
                    i] else 'outside_verification_budget'
            results.append(dict(case_id=k, mode=mode, classical_score=float(c[i]), semantic_score=None if sem is None else float(sem[i]), hybrid_score=None if h is None else float(h[i]), screening_score=float(
                scores[i]), screening_threshold=threshold, screening_alert=bool(gate[i]), maintenance_alert=bool(keep), evidence_available=bool(available[i]), verified=bool(rt[i]), routing_reason=reason, provenance=r.get('provenance'), **ev))
        return dict(mode=mode, notice=NOTICE, policy_note='On-demand demonstration; not the evaluated 10% policy.' if mode == 'deep' else CPU_POLICY['method'] if mode == 'cpu' else 'Frozen research policy', count=len(rows), verified=int(rt.sum()), budget_cap=math.floor(.1*len(rows)) if mode == 'selective' else (1 if mode == 'deep' else 0), alerts=sum(x['maintenance_alert'] for x in results), runtime_seconds=time.perf_counter()-start, results=results)
