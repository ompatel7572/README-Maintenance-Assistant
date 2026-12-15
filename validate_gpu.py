"""Run on CUDA with BF16. Optional full raw dataset path for identical-input comparison."""
import argparse,json
import numpy as np
import pandas as pd
from engine import Engine,ROOT,normalize,frame_for
from src import common,data,screening
p=argparse.ArgumentParser();p.add_argument('--source',help='Original JSONL directory or ZIP');p.add_argument('--n',type=int,default=20);args=p.parse_args()
e=Engine(True)
if args.source:
    # Compare against original frozen development R1 scores using actual full inputs.
    ref=pd.read_csv(ROOT/'results/01_screening/development_predictions.csv').head(args.n);want=set(ref.case_id);rows=[]
    for _,r in data.raw_iter(args.source):
        k=common.key(r['repo_name'],r['pr_number'])
        if k in want:rows.append(r);want.remove(k)
        if not want:break
    if want:raise RuntimeError('Missing archived development cases')
else:
    rows=[json.loads(x) for x in (ROOT/'examples/prs.jsonl').read_text().splitlines()];ref=None
result=e.predict(rows,'hybrid');print('Hybrid completed:',result['count'])
if ref is not None:
    got=pd.DataFrame(result['results']).set_index('case_id').loc[ref.case_id]
    for a,b,tol in [('classical_score','classical',1e-6),('semantic_score','joint_r16',.01),('hybrid_score','hybrid',.01)]:
        diff=float(np.max(np.abs(got[a].to_numpy()-ref[b].to_numpy())));print(a,'max absolute delta',diff);assert diff<=tol,(a,diff)
# Force one eligible PR through actual on-demand verification if possible.
for row,score in zip(rows,result['results']):
    if score['evidence_available'] and score['hybrid_score']>=.121876210609403:
        deep=e.predict([row],'deep');assert deep['verified']==1;print('Deep verification completed',deep['results'][0]['verifier_score']);break
else:raise RuntimeError('No eligible positive fixture for deep verification; supply more cases')
batch=e.predict(rows,'selective');assert batch['verified']<=len(rows)//10;print('Selective batch:',batch['verified'],'/',len(rows),'cap',batch['budget_cap']);print('GPU smoke checks passed; full Qwen score parity still requires the identical reference cohort and batch composition.')
