"""Deterministic CPU unit and synthetic integration checks. No dataset or model downloads."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src import features as f, rules, retrieval as r, data, policy, verifier, screening


class Token:
    """Toy tokenizer used only for logic tests, NOT research evaluation."""
    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    unk_token_id = 3
    def convert_tokens_to_ids(self, x): return 4

    def encode(self, s, add_special_tokens=False, truncation=False, max_length=None, **
               kw): return [ord(c)+5 for c in s[:max_length]] if max_length else [ord(c)+5 for c in s]
    def decode(self, ids, **kw): return ''.join(chr(x-5)
                                                for x in ids if x >= 5)


class Embed:
    def encode(self, docs, **kw):
        a = np.array([[len(x), x.lower().count('timeout')+1,
                     x.lower().count('connect')+1] for x in docs], float)
        return a/np.linalg.norm(a, axis=1)[:, None]


def rec(old='def connect(host, timeout=30):', new='def connect(host, timeout=60):'):
    return {'repo_name': 'demo/repo', 'pr_number': 1, 'pr_title': 'Change README timeout', 'pr_description': 'https://example.org', 'readme_base': '# Install\npip install x\n# Config\nDefault timeout is 30\n# Usage\nCall connect()', 'files_patch': {'client.py': '@@ -1 +1 @@\n-'+old+'\n+'+new, 'README.md': '@@ -1 +1 @@\n-old\n+leaked'}, 'files_changed': ['client.py', 'README.md'], 'line_positions': [4]}


class Core(unittest.TestCase):
    def test_features(self):
        self.assertEqual(len(f.NAMES), 80)
        self.assertEqual(len(set(f.NAMES)), 80)
        self.assertEqual(f.marker_values('TODO fixme Version bug', [
                         0, 0, 0, .8, .3, 0]), [1, 1, 1, 1, .5])
        self.assertEqual(f.marker_values(
            'debug versioning todoing', [0]*6), [0, 0, 0, 0, 0])
        self.assertNotIn('readme', f.pr_text(rec()).lower())
        self.assertNotIn('leaked', f.extract_code(rec()))
        a, b, c = f.features_from_text('a', 'b', 'a')
        patch, _, _ = f.patch_feature_record(rec())
        self.assertEqual([len(a), len(b), len(c), len(patch)], [9, 8, 10, 42])
        self.assertTrue(np.isfinite(a+b+c+patch).all())

    def test_rules(self):
        def changes(p, o, n): return [x['change']
                                      for x in rules.extract_rules(p, 1, o, n)]
        self.assertEqual(changes('a.py', [(1, 'def f(x):')], [
                         (1, 'def f(x,y):')]), ['modified_declaration'])
        self.assertEqual(changes('a.py', [(1, 'def f(x):')], [
                         (1, 'def g(x):')]), ['possible_rename'])
        self.assertEqual(changes('a.py', [(1, 'def f(x):')], []), [
                         'removed_declaration'])
        self.assertEqual(changes('a.py', [], [(1, 'def g(x):')]), [
                         'added_declaration'])
        self.assertEqual(changes('a.yaml', [(1, 'timeout: 30')], [
                         (1, 'timeout: 60')]), ['modified_config'])
        self.assertEqual(changes('a.yaml', [(1, 'timeout: 30')], []), [
                         'removed_config'])
        self.assertEqual(
            changes('a.yaml', [], [(1, 'timeout: 60')]), ['added_config'])
        self.assertEqual(
            list(rules.complete_hunks('@@ -1,2 +1,2 @@\n-a\n+b')), [])
        self.assertNotIn('possible_rename', changes(
            'a.py', [(1, 'def f(x):'), (2, 'def h(x):')], [(1, 'def g(x):')]))
        self.assertEqual(rules.category('tests/a.py'), 'test_or_vendor')
        self.assertEqual(rules.category('README.md'), 'documentation')
        self.assertEqual(r.structured_query([], r.RetrievalConfig()), '')

    def test_context(self):
        x = rec()
        rr = rules.audit_record(x)['rules']
        q = r.structured_query(rr, r.RetrievalConfig())
        self.assertTrue(q)
        t = Token()
        model = Embed()
        rows, _ = verifier.make_context_block(
            [('k', x, rr, q), ('fallback', x, [], '')], model, t)
        self.assertEqual(rows[1]['raw_ids'], rows[1]['structured_ids'])
        self.assertEqual(rows[1]['raw_ids'], rows[1]['s2_raw_ids'])
        self.assertTrue(all(len(row[c]) <= 2048 for row in rows for c in (
            'raw_ids', 'structured_ids', 's2_raw_ids', 's2_no_rule_ids')))
        op, _ = verifier.operational_context_block(
            [('k', x, rr, q), ('fallback', x, [], '')], model, t)
        self.assertEqual(op[0]['structured_ids'], rows[0]['structured_ids'])
        self.assertEqual(op[1]['structured_ids'], rows[1]['structured_ids'])
        self.assertEqual(r.readme_sections(
            x['readme_base'])[0]['start_line'], 1)

    def test_policy(self):
        rng = np.random.default_rng(12)
        N = 400
        y = rng.integers(0, 2, N)
        s = rng.random(N)
        av = rng.random(N) > .2
        v = rng.random(N)
        v[~av] = np.nan
        d = pd.DataFrame(dict(case_id=[f'c{i}' for i in range(N)], repo_key=[f'r{i%20}' for i in range(
            N)], label=y, r1_score=s, evidence_available=av, s1_structured=v, s1_raw=v, s2_raw=v, s2_structured=v, s2_no_rule=v, fold=np.arange(N) % 5))
        for n, spec in policy.SPECS.items():
            cfg = policy.fit(d, .98, spec)
            g, rt, k = policy.apply(d, cfg)
            self.assertFalse((k & ~g).any())
            self.assertFalse((rt & ~av).any())
            self.assertLessEqual(rt.sum(), int(spec[1]*N))
            self.assertGreaterEqual(policy.metrics(
                policy.eval_config(d, cfg))['recall'], .98)
        pp, c, g = policy.nested(d, policy.SPECS['proposed'], 'proposed')
        self.assertEqual(len(pp), N)
        self.assertEqual(len(c), 5)
        base = pp.assign(method='base')
        q = pd.concat([pp, base])
        self.assertTrue(all(abs(
            x['delta']) < 1e-12 for x in policy.paired_decisions(q, 'base', 'proposed', 100)))

    def test_classical(self):
        rows = []
        for i in range(30):
            x = rec(new=f'def connect(host, timeout={60+i%3}):')
            old, new = f.extract_diff_sides(x)
            a, b, c = f.features_from_text(old, new, x['readme_base'])
            p, _, _ = f.patch_feature_record(x)
            rows.append(dict(pr_text=f'change config server {"alpha" if i%2 else "beta"}', code_text=f.extract_code(x), readme=x['readme_base']+(
                ' option testing' if i % 2 else ' usage example'), removed=old, added=new, numeric=a+b+c+p, split='train' if i < 24 else 'validation', label=i % 2, readme_relevant=x['readme_base']))
        frame = pd.DataFrame(rows)
        vs = screening.vectorizers(frame)
        X, N = screening.matrices(frame, vs)
        self.assertEqual(N.shape, (30, 80))
        self.assertEqual(X.shape[0], 30)
        joint = screening.tokenize(frame, Token(), 'joint')
        code = screening.tokenize(frame, Token(), 'code_only')
        self.assertEqual(joint.shape, (30, 256))
        self.assertEqual(code.shape, (30, 256))
        self.assertTrue(np.all(joint[:, :153] == code[:, :153]) or np.all(
            (code != 0).sum(1) <= (joint != 0).sum(1)))


if __name__ == '__main__':
    unittest.main()
