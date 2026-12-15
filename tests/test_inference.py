import unittest
import json
from unittest.mock import patch
import pandas as pd
import numpy as np
from fastapi.testclient import TestClient
from engine import Engine, ROOT, normalize, frame_for, POLICIES
from src import screening, policy, common
from cpu_api import app


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(x) for x in (
            ROOT/'examples/prs.jsonl').read_text().splitlines()]
        cls.engine = Engine()

    def test_cpu(self):
        result = self.engine.predict(self.rows, 'cpu')
        self.assertEqual(result['count'], len(self.rows))
        self.assertEqual(result['verified'], 0)
        rows = [normalize(r) for r in self.rows]
        ids = [common.key(r['repo_name'], r['pr_number']) for r in rows]
        m = pd.DataFrame({'case_id': ids, 'repo_key': [
                         r['repo_name'] for r in rows], 'label': 0, 'split': 'fixture'})
        with patch('src.screening.data.records', return_value=iter(zip(ids, rows))):
            ref = screening.make_frame(None, m)
        np.testing.assert_allclose(self.engine.classical(
            frame_for(rows)), screening.classical_predict(ref, ROOT), rtol=0, atol=1e-12)

    def test_ignore_labels(self):
        a = self.engine.predict(self.rows, 'cpu')['results']
        b = self.engine.predict([dict(r, label=1, diff_file='secret', line_positions=[
                                1]) for r in self.rows], 'cpu')['results']
        self.assertEqual(a, b)

    def test_missing_and_duplicates(self):
        with self.assertRaises(ValueError):
            self.engine.predict([dict(self.rows[0], readme_base='')], 'cpu')
        with self.assertRaises(ValueError):
            self.engine.predict([self.rows[0]]*2, 'cpu')
        with self.assertRaises(ValueError):
            self.engine.predict(self.rows, 'selective')

    def test_frozen_policy_replay(self):
        d = pd.read_csv(ROOT/'results/03_cascade/test_verifier_scores.csv')
        p = pd.read_csv(ROOT/'results/03_cascade/final_test_predictions.csv')
        g, rt, keep = policy.apply(d, POLICIES['proposed'])
        ref = p[p.method == 'proposed'].set_index('case_id').loc[d.case_id]
        np.testing.assert_array_equal(rt, ref.routed)
        np.testing.assert_array_equal(keep, ref.keep)
        self.assertEqual(int(rt.sum()), 393)
        self.assertEqual(policy.route(
            d.iloc[:1], np.ones(1, bool), .1, 'lowest').sum(), 0)

    def test_api(self):
        with TestClient(app) as c:
            self.assertEqual(c.get('/health').status_code, 200)
            r = c.post('/v1/screen', json={'records': self.rows})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()['count'], len(self.rows))
            self.assertEqual(
                c.post('/v1/screen', json={'records': []}).status_code, 422)
            self.assertEqual(c.get('/v1/research/summary').status_code, 200)


if __name__ == '__main__':
    unittest.main()
