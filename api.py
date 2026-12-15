from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from engine import Engine, ROOT
from github_input import fetch_pr
import pandas as pd


class Request(BaseModel):
    records: list[dict] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)


def make_app(gpu=False):
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = Engine(gpu)
        yield
    app = FastAPI(title='README Maintenance Assistant — GPU' if gpu else 'README Maintenance Assistant — CPU',
                  version='1.0.0', lifespan=lifespan)

    @app.get('/health')
    def health(): return {'status': 'ready', 'service': 'gpu' if gpu else 'cpu',
                          'neural_models': 'lazy loaded' if gpu else 'not applicable'}

    def run(req, mode):
        try:
            if not 1 <= len(req.records)+len(req.urls) <= 1000:
                raise ValueError('Provide 1–1000 records or URLs')
            if len(req.urls) > 20:
                raise ValueError(
                    'At most 20 live URLs per request; use JSONL for larger cohorts')
            return app.state.engine.predict(req.records+[fetch_pr(u) for u in req.urls], mode)
        except ValueError as e:
            raise HTTPException(422, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(
                503, detail=f'Inference or source retrieval failed: {type(e).__name__}: {e}') from e

    @app.post('/v1/screen')
    def screen(req: Request): return run(req, 'cpu' if not gpu else 'hybrid')
    if gpu:
        @app.post('/v1/analyze')
        def deep(req: Request): return run(req, 'deep')
        @app.post('/v1/analyze/batch')
        def batch(req: Request): return run(req, 'selective')

    @app.get('/v1/research/summary')
    def summary():
        files = {'rq1': '01_screening/final_model_metrics.csv', 'rq2': '02_verification/verifier_metrics.csv',
                 'rq3': '03_cascade/final_test_metrics.csv', 'cost': '04_analysis/operational_summary.csv', 'dataset': '00_dataset/split_totals.csv'}
        return {k: pd.read_csv(ROOT/'results'/f).astype(object).where(lambda d: d.notna(), None).to_dict('records') for k, f in files.items()}
    return app
