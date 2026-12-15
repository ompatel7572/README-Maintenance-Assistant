"""RQ2: structural rule extraction, matched BGE contexts, fresh S1/S2 training."""
from .common import *
from . import data, rules, retrieval as r
from collections import Counter, defaultdict
import gc
import math
import re
CFG = r.RetrievalConfig()
PREFIX = 'Predict historical README maintenance from the original README and non-documentation source changes.\nOriginal README:\n'
MIDDLE = '\nNon-documentation source changes:\n'
SUFFIX = '\nMaintenance classification:'
WORD = re.compile(r'[A-Za-z_][A-Za-z0-9_]{1,}')
# The extractor uses *_config; map to the historical structured-query priority vocabulary.
# Keep names visible as extracted and explicitly apply intended priority (bug correction).
r.PRIORITY.update(
    {'modified_config': 0, 'removed_config': 2, 'added_config': 3})


def terms(s): return {w.lower() for w in WORD.findall(s)}
def overlap(a, b): return len(a & b)/math.sqrt(max(1, len(a))*max(1, len(b)))


def enc(tok, s, n): return tok.encode(s, add_special_tokens=False,
                                      truncation=True, max_length=n) if n > 0 else []


def prompt(tok): return [enc(tok, PREFIX, 128),
                         enc(tok, MIDDLE, 64), enc(tok, SUFFIX, 64)]


def source_ids(tok, record, cap):
    # Historical R3 source windows: 18 lines every 12, best per file before other windows.
    vocab = terms(record['readme_base'])
    best = []
    others = []
    for path, patch in sorted(data.usable(record).items()):
        windows = []
        for h in re.split(r'(?=^@@ -\d+)', patch, flags=re.M):
            lines = h.splitlines()
            if not lines or not data.HUNK.match(lines[0]):
                continue
            for i in range(1, len(lines), 12):
                w = lines[i:i+18]
                if any(x.startswith(('+', '-')) for x in w):
                    text = path+'\n'+lines[0][:200] + \
                        '\n'+'\n'.join(x[:500] for x in w)
                    windows.append((overlap(terms(text), vocab), text))
        if windows:
            windows.sort(key=lambda x: -x[0])
            best.append(windows[0])
            others += windows[1:]
    best.sort(key=lambda x: -x[0])
    others.sort(key=lambda x: -x[0])
    ids = []
    for _, text in best+others:
        if cap-len(ids) < 20:
            break
        ids += enc(tok, text+'\n', cap-len(ids))
    return ids


def extract(source, root):
    root = Path(root)
    out = root/'results/02_verification'
    out.mkdir(parents=True, exist_ok=True)
    dump(out/'retrieval_configuration.json', dict(model=r.MODEL, revision=r.REVISION,
         config=r.CFG.__dict__ if hasattr(r, 'CFG') else CFG.__dict__, priority=r.PRIORITY))
    m = data.manifest(root).query("split != 'test'")
    meta = m.set_index('case_id')
    summary = []
    sample_by = defaultdict(list)
    rng = np.random.default_rng(42)
    seen_count = Counter()
    rulepath = out/'candidate_rules.jsonl'
    tmp = rulepath.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as fh:
        for k, rec in data.records(source, m, m.case_id):
            a = rules.audit_record(rec)
            rs = a.pop('rules')
            query = r.structured_query(rs, CFG)
            row = dict(case_id=k, split=meta.loc[k, 'split'], label=int(
                meta.loc[k, 'label']), usable_query=bool(query), **a)
            summary.append(row)
            fh.write(json.dumps(dict(case_id=k, rules=rs,
                     query=query), ensure_ascii=False)+'\n')
            # Deterministic reservoir per category. Store source hunk for manual checking.
            for item in rs:
                cat = item['change']
                seen_count[cat] += 1
                pool = sample_by[cat]
                j = int(rng.integers(seen_count[cat]))
                if len(pool) < 10 or j < 10:
                    patch = (rec.get('files_patch') or {}).get(
                        item['path'], '')
                    hs = list(rules.complete_hunks(patch))
                    h = next((x for x in hs if x[0] == item['hunk']), None)
                    payload = dict(case_id=k, category=cat, rule=item, hunk=h)
                    if len(pool) < 10:
                        pool.append(payload)
                    else:
                        pool[j] = payload
    tmp.replace(rulepath)
    d = pd.DataFrame(summary)
    csv(out/'rule_inventory.csv', d)
    agg = d.groupby('split').agg(N=('case_id', 'size'), rule_cases=('has_rule', 'sum'), old_match_cases=('has_old_match', 'sum'), usable_queries=(
        'usable_query', 'sum'), rules=('rule_count', 'sum'), supported_files=('supported_files', 'sum'), complete_hunks=('complete_hunks', 'sum')).reset_index()
    agg['rule_coverage'] = agg.rule_cases/agg.N
    csv(out/'rule_coverage.csv', agg)
    catcols = [x for x in d if x.startswith('n_')]
    csv(out/'rule_category_distribution.csv', d[catcols].sum().rename(
        'count').reset_index().rename(columns={'index': 'category'}))
    langs = Counter()
    for x in load_jsonl(rulepath):
        for rr in x['rules']:
            langs[(Path(rr['path']).suffix.lower(), rr['change'])] += 1
    csv(out/'rule_language_distribution.csv',
        pd.DataFrame([dict(extension=a, category=b, count=c) for (a, b), c in langs.items()]))
    review = []
    for cat, pool in sorted(sample_by.items()):
        for item in pool:
            review.append(dict(review_id=f'RULE{len(review)+1:03}', **item))
    jsonl(out/'rule_review_packet.jsonl', review)
    reviewdir = root/'reviews'
    reviewdir.mkdir(exist_ok=True)
    for who in ('A', 'B'):
        p = reviewdir/f'rules_reviewer_{who}.csv'
        if not p.exists():
            csv(p, pd.DataFrame(
                {'review_id': [x['review_id'] for x in review], 'assessment': '', 'notes': ''}))
    dump(out/'rule_review_sampling.json', dict(target=70, actual=len(review), counts=dict(seen_count),
         sampling='seed42 reservoir per category; no test data; judgments pending'))
    return agg


def sample_manifest(root):
    root = Path(root)
    m = data.manifest(root)
    p = root/'results/02_verification/slm_sample_manifest.csv'
    train = m.query("split=='train' and evidence_available")
    val = m.query("split=='validation' and evidence_available")
    tr = []
    # Recover historical two-stage selection without training S0: initial 500/class then extra 1500/class.
    for y in (0, 1):
        pool = train[train.label == y].sort_values('case_id')
        old = pool.sample(n=500, random_state=42+y)
        extra = pool[~pool.case_id.isin(old.case_id)].sample(
            n=1500, random_state=142+y)
        tr.extend([old, extra])
    t = pd.concat(tr).sample(frac=1, random_state=42)
    ck = val.sort_values('case_id').sample(n=400, random_state=42)
    t = t.assign(role='train')
    ck = ck.assign(role='checkpoint')
    ev = m.query("split=='validation'")
    ev = ev[~ev.case_id.isin(ck.case_id)].assign(role='cascade')
    result = pd.concat([t, ck, ev], ignore_index=True)
    require(result.case_id.is_unique and len(t) == 4000 and len(ck) ==
            400 and ck.label.nunique() == 2, 'Invalid verifier sample')
    csv(p, result[['case_id', 'repo_key', 'label',
        'split', 'role', 'evidence_available']])
    return result


def encoder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(r.MODEL, revision=r.REVISION, device='cuda')
    model.max_seq_length = CFG.max_seq_length
    return model


def pack_doc(tok, sections, ranking, raw_query, doccap):
    ids = []
    used = []
    selected = [sections[int(i)] for i in ranking[:3]]
    for i, s in enumerate(selected):
        rem = doccap-len(ids)
        if rem <= 0:
            break
        e = r.pack_section_window(s, raw_query, char_cap=CFG.pack_chars)
        part = enc(tok, e['text']+'\n', max(1, rem//(len(selected)-i)))
        ids += part
        if part:
            # line-range visible proxy; true packed end conservatively count complete lines
            decoded = tok.decode(part, skip_special_tokens=False)
            nlines = max(1, decoded.count('\n') +
                         int(decoded.endswith('\n') is False))
            end = min(e['excerpt_end_line'], e['excerpt_start_line']+nlines-1)
            used.append(dict(section_id=s['section_id'], heading=s['heading'], start_line=s['start_line'],
                        end_line=s['end_line'], excerpt_start=e['excerpt_start_line'], packed_end=end, text=decoded, tokens=len(part)))
    return ids, used


def make_context_block(items, model, tok, structured=True):
    fixed = prompt(tok)
    doccap = 850
    codecap = 2048-sum(map(len, fixed))-1-doccap
    cases = []
    all_docs = []
    qs = []
    t0 = time.perf_counter()
    for k, rec, rr, q in items:
        cleaned = {'readme_base': rec['readme_base'],
                   'files_patch': data.usable(rec)}
        raw = r.code_query(cleaned, CFG)
        sections = r.readme_sections(cleaned['readme_base'])
        code = source_ids(tok, cleaned, codecap)
        require(sections and code, 'Inventory/context mismatch '+k)
        raw = raw or tok.decode(code)
        active = bool(q) and structured
        start = len(all_docs)
        all_docs += [(s['heading']+'\n'+s['text'])[:CFG.max_doc_chars]
                     for s in sections]
        qs.append(r.INSTRUCTION+raw[:CFG.max_query_chars])
        qi = len(qs)-1
        if active:
            qs.append(r.INSTRUCTION+q[:CFG.max_query_chars])
        cases.append((k, rec, rr, q, raw, sections, code,
                     start, len(all_docs), qi, active))
    emb = model.encode(all_docs, batch_size=64, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False)
    qe = model.encode(qs, batch_size=64, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False)
    out = []
    for k, rec, rr, q, raw, sections, code, a, b, qi, active in cases:
        ra = r.order(emb[a:b]@qe[qi])
        st = r.order(emb[a:b]@qe[qi+1]) if active else ra
        d1, u1 = pack_doc(tok, sections, ra, raw, doccap)
        d2, u2 = pack_doc(tok, sections, st, raw, doccap)
        require(d1 and d2, 'Empty packed README '+k)
        def ids(doc, c): return fixed[0]+doc+fixed[1]+c+fixed[2]
        rule = []
        prefix = '\nCandidate source change rules (inferred from partial patches; may be incomplete):\n'
        chosen = []
        for line in q.splitlines():
            trial = tok.encode(
                prefix+'\n'.join(chosen+[line])+'\n', add_special_tokens=False)
            if len(trial) <= 192:
                rule = trial
                chosen.append(line)
        # Preserve identical code tokens in both S1 contexts; S2 may displace raw code.

        def aug(doc):
            keep = min(len(code), 2048-sum(map(len, fixed))-len(doc)-len(rule))
            require(keep > 0, 'No code remains')
            return ids(doc, code[:keep]+rule), ids(doc, code[:keep]), len(code)-keep
        a1, no, disp1 = aug(d1)
        a2, _, disp2 = aug(d2)
        rawids = ids(d1, code)
        stids = ids(d2, code)
        require(max(map(len, [rawids, stids, a1, a2, no]))
                <= 2048, 'Exceeded input budget')
        # Anchor diagnostics: original line_positions are proxy historical edit coordinates.
        nlines = len(rec['readme_base'].splitlines())
        anchors = {min(int(x), nlines) for x in (
            rec.get('line_positions') or []) if type(x) is int and 1 <= x <= nlines+1}

        def diag(order, used):
            hits = [i for i, j in enumerate(order, 1) if any(sections[int(
                j)]['start_line'] <= x <= sections[int(j)]['end_line'] for x in anchors)]
            return dict(evaluable=bool(anchors), hit3=bool(hits and hits[0] <= 3), mrr=1/hits[0] if hits else 0., packed_visible=any(v['excerpt_start'] <= x <= v['packed_end'] for v in used for x in anchors))
        out.append(dict(case_id=k, raw_ids=rawids, structured_ids=stids, s2_raw_ids=a1, s2_structured_ids=a2, s2_no_rule_ids=no, rule_tokens=len(rule), rule_active=active, raw_query=raw, structured_query=q, rule_count=len(rr), raw_sections=u1,
                   structured_sections=u2, raw_diag=diag(ra, u1), structured_diag=diag(st, u2), doc_tokens_raw=len(d1), doc_tokens_structured=len(d2), code_tokens=len(code), displaced_raw=disp1, displaced_structured=disp2, context_changed=d1 != d2))
    return out, time.perf_counter()-t0


def context_batches(source, root, m, cache_name, mode='both', fresh=False):
    import torch
    from transformers import AutoTokenizer
    root = Path(root)
    cache = root/'cache'/cache_name
    cache.mkdir(parents=True, exist_ok=True)
    m = m[m.evidence_available].copy()
    expected = set(m.case_id)
    lookup = m.set_index('case_id')
    guard(root, cache_name, {'manifest': sha(root/'manifests/dataset_manifest.csv'), 'cases_sha': hashlib.sha256(
        '\n'.join(sorted(expected)).encode()).hexdigest(), 'mode': mode, 'revision': r.REVISION, 'qwen': QWEN_REV})
    done = set()
    seconds = 0
    for p in sorted(cache.glob('part_*.json')):
        x = json.loads(p.read_text())
        seconds += x['seconds']
        ids = {z['case_id'] for z in x['rows']}
        require(ids <= expected and not (ids & done), 'Invalid context cache')
        done |= ids
    remaining = expected-done
    if remaining:
        tok = AutoTokenizer.from_pretrained(
            QWEN, revision=QWEN_REV, use_fast=True)
        model = encoder()
        pending = []
        i = len(list(cache.glob('part_*.json')))
        rulefile = root/'results/02_verification/candidate_rules.jsonl'
        rulemap = {x['case_id']: (x['rules'], x['query']) for x in load_jsonl(
            rulefile) if x['case_id'] in remaining} if rulefile.exists() and not m.split.eq('test').all() else {}

        def flush():
            nonlocal i, seconds
            rows, sec = make_context_block(
                pending, model, tok, structured=mode != 'raw')
            seconds += sec
            dump(cache/f'part_{i:05}.json', dict(rows=rows, seconds=sec))
            i += 1
            done.update(x['case_id'] for x in rows)
            pending.clear()
            if i % 20 == 0:
                print(cache_name, len(done), '/', len(expected), flush=True)
        for k, rec in data.records(source, m, remaining):
            if k in rulemap:
                rr, q = rulemap[k]
            else:
                rr = rules.audit_record(rec)['rules'] if mode != 'raw' else []
                q = r.structured_query(rr, CFG)
            pending.append((k, rec, rr, q))
            if len(pending) >= 16:
                flush()
        if pending:
            flush()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    require(done == expected, 'Context cache incomplete')
    rows = []
    for p in sorted(cache.glob('part_*.json')):
        rows.extend(json.loads(p.read_text())['rows'])
    for x in rows:
        x['label'] = int(lookup.loc[x['case_id'], 'label'])
        x['repo_key'] = str(lookup.loc[x['case_id'], 'repo_key'])
        x['role'] = str(lookup.loc[x['case_id'], 'role']
                        ) if 'role' in lookup else 'test'
    dump(cache/'summary.json', {'N': len(rows), 'seconds': seconds})
    return rows, seconds


def qwen_base(classifier=True):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
    require(torch.cuda.is_available()
            and torch.cuda.is_bf16_supported(), 'Use L4/A100 BF16 GPU')
    tok = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REV, use_fast=True)
    tok.padding_side = 'right'
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=['score'])
    cls = AutoModelForSequenceClassification if classifier else AutoModelForCausalLM
    kwargs = {'num_labels': 2,
              'pad_token_id': tok.pad_token_id} if classifier else {}
    m = cls.from_pretrained(QWEN, revision=QWEN_REV, quantization_config=quant,
                            torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa', **kwargs)
    m.config.use_cache = False
    return m, tok


def train_one(root, rows, name, field):
    import torch
    from transformers import Trainer, TrainingArguments, DataCollatorWithPadding, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    root = Path(root)
    rd = root/'models/verification'/name
    rd.mkdir(parents=True, exist_ok=True)
    done = rd/'done.json'
    tr = sorted([x for x in rows if x['role'] == 'train'],
                key=lambda x: x['case_id'])
    ck = sorted([x for x in rows if x['role'] == 'checkpoint'],
                key=lambda x: x['case_id'])
    require(len(tr) == 4000 and len(ck) == 400, 'Bad training cohort')
    ident = {'field': field, 'model_revision': QWEN_REV, 'input_sha': hashlib.sha256(
        json.dumps([(x['case_id'], x[field], x['label']) for x in tr+ck]).encode()).hexdigest()}
    guard(root, name, ident)
    if done.exists():
        return json.loads(done.read_text())
    set_seed(42)
    model, tok = qwen_base()
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=.05, bias='none', target_modules=[
                           'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], modules_to_save=['score']))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    torch.cuda.reset_peak_memory_stats()

    class DS(torch.utils.data.Dataset):
        def __init__(self, d): self.d = d
        def __len__(self): return len(self.d)
        def __getitem__(self, i): x = self.d[i]; return {
            'input_ids': x[field], 'attention_mask': [1]*len(x[field]), 'labels': x['label']}

    def met(p):
        z = torch.as_tensor(p.predictions).float().softmax(-1).numpy()[:, 1]
        return {'auc': roc_auc_score(p.label_ids, z), 'average_precision': average_precision_score(p.label_ids, z)}
    args = TrainingArguments(output_dir=str(rd/'checkpoints'), num_train_epochs=2, per_device_train_batch_size=1, per_device_eval_batch_size=4, gradient_accumulation_steps=16, learning_rate=1e-4, warmup_ratio=.05, lr_scheduler_type='cosine', weight_decay=.01, max_grad_norm=1, bf16=True, fp16=False, optim='paged_adamw_8bit',
                             gradient_checkpointing=False, group_by_length=True, eval_strategy='epoch', save_strategy='epoch', save_total_limit=2, load_best_model_at_end=True, metric_for_best_model='average_precision', greater_is_better=True, logging_steps=10, report_to='none', seed=42, data_seed=42, dataloader_num_workers=0, remove_unused_columns=True)
    trainer = Trainer(model=model, args=args, train_dataset=DS(tr), eval_dataset=DS(
        ck), data_collator=DataCollatorWithPadding(tok, pad_to_multiple_of=8), compute_metrics=met)
    last = get_last_checkpoint(
        str(rd/'checkpoints')) if (rd/'checkpoints').exists() else None
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=last)
    metrics = trainer.evaluate()
    trainer.model.save_pretrained(rd/'best_adapter', safe_serialization=True)
    tok.save_pretrained(rd/'tokenizer')
    csv(rd/'training_history.csv', pd.DataFrame(trainer.state.log_history))
    result = dict(name=name, trainable_params=trainable, steps=trainer.state.global_step,
                  seconds_this_session=time.perf_counter()-t0, peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30, **metrics)
    dump(done, result)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def load_qwen(root, name):
    from peft import PeftModel
    model, tok = qwen_base()
    model = PeftModel.from_pretrained(model, str(
        Path(root)/'models/verification'/name/'best_adapter'), is_trainable=False)
    return model.eval(), tok


def score_rows(model, tok, rows, field, batch=4):
    import torch
    if not rows:
        return np.array([]), dict(seconds=0, tokens=0, padded_tokens=0, peak_gpu_gib=0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    scores = []
    tokens = padded = 0
    with torch.inference_mode():
        for i in range(0, len(rows), batch):
            items = rows[i:i+batch]
            ids = [x[field] for x in items]
            tokens += sum(map(len, ids))
            b = tok.pad({'input_ids': ids, 'attention_mask': [
                        [1]*len(x) for x in ids]}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
            padded += b.input_ids.numel()
            b = {k: v.cuda() for k, v in b.items()}
            z = model(**b).logits.float().softmax(-1)[:, 1]
            scores.extend(z.cpu().numpy())
    torch.cuda.synchronize()
    return np.array(scores), dict(seconds=time.perf_counter()-start, tokens=tokens, padded_tokens=padded, peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)


def zero_shot(rows, root):
    # Proper chat formatting; score normalized next-token Yes/No, not generated rationale.
    import torch
    model, tok = qwen_base(False)
    tok.padding_side = 'right'
    model.eval()
    answers = [tok.encode(x, add_special_tokens=False) for x in ('No', 'Yes')]
    require(all(len(x) == 1 for x in answers), 'Answer token split')
    aid = [x[0] for x in answers]
    fixed = prompt(tok)
    out = []
    with torch.inference_mode():
        for i in range(0, len(rows), 4):
            batch = []
            for x in rows[i:i+4]:
                # Decode same evidence text from original raw IDs; chat overhead may truncate tail; record.
                text = tok.decode(x['raw_ids'], skip_special_tokens=True)
                instruction = 'Answer Yes or No only. Does this source change require README maintenance?\n'
                ids = tok.apply_chat_template(
                    [{'role': 'user', 'content': instruction+text}], tokenize=True, add_generation_prompt=True)
                removed = max(0, len(ids)-2048)
                if removed:
                    # Rebuild with a bounded evidence prefix, retaining chat suffix.
                    original = tok.encode(text, add_special_tokens=False)
                    text = tok.decode(
                        original[:max(1, len(original)-removed-16)])
                    ids = tok.apply_chat_template(
                        [{'role': 'user', 'content': instruction+text}], tokenize=True, add_generation_prompt=True)
                require(len(ids) <= 2048, 'Zero-shot prompt too long')
                batch.append((ids, removed))
            inputs = tok.pad({'input_ids': [a for a, _ in batch], 'attention_mask': [
                             [1]*len(a) for a, _ in batch]}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
            inputs = {k: v.cuda() for k, v in inputs.items()}
            z = model(**inputs).logits[torch.arange(len(batch), device='cuda'),
                                       inputs['attention_mask'].sum(1)-1][:, aid].float().softmax(-1)[:, 1].cpu().numpy()
            out.extend(dict(case_id=x['case_id'], zero_shot=float(
                p), chat_overflow_tokens=b[1]) for x, p, b in zip(rows[i:i+4], z, batch))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    csv(Path(root)/'results/02_verification/zero_shot_predictions.csv', pd.DataFrame(out))
    return pd.DataFrame(out)


def evaluate_dev(root, rows):
    import torch
    root = Path(root)
    out = root/'results/02_verification'
    ev = [x for x in rows if x['role'] == 'cascade']
    d = pd.DataFrame([dict(case_id=x['case_id'], label=x['label'], repo_key=x['repo_key'], rule_active=x['rule_active'], rule_tokens=x['rule_tokens'], context_changed=x['context_changed'],
                     displaced_raw=x['displaced_raw'], displaced_structured=x['displaced_structured'], raw_tokens=len(x['raw_ids']), structured_tokens=len(x['structured_ids'])) for x in ev])
    timing = []
    for name, fields in [('s1', [('s1_raw', 'raw_ids'), ('s1_structured', 'structured_ids')]), ('s2', [('s2_raw', 's2_raw_ids'), ('s2_structured', 's2_structured_ids'), ('s2_no_rule', 's2_no_rule_ids')])]:
        model, tok = load_qwen(root, name)
        for col, field in fields:
            p, stat = score_rows(model, tok, ev, field)
            d[col] = p
            timing.append(dict(method=col, **stat))
            print(col, ranking(d.label, p), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    z = zero_shot(ev, root)
    d = d.merge(z, on='case_id', validate='one_to_one')
    csv(out/'paired_verifier_scores.csv', d)
    csv(out/'offline_inference_cost.csv', pd.DataFrame(timing))
    metrics = []
    cols = ['zero_shot', 's1_raw', 's1_structured',
            's2_raw', 's2_structured', 's2_no_rule']
    for subset, g in [('all', d), ('rule_active', d[d.rule_active])]:
        for c in cols:
            if g.label.nunique() == 2:
                metrics.append(dict(cohort=subset, method=c,
                               **ranking(g.label, g[c])))
    csv(out/'verifier_metrics.csv', pd.DataFrame(metrics))
    boot = []
    for a, b in [('zero_shot', 's1_raw'), ('s1_raw', 's1_structured'), ('s1_raw', 's2_raw'), ('s2_raw', 's2_structured'), ('s1_structured', 's2_structured'), ('s2_no_rule', 's2_raw')]:
        boot += paired_rank(d, a, b)
    csv(out/'verifier_bootstrap.csv', pd.DataFrame(boot))
    diags = []
    for x in ev:
        for variant in ('raw', 'structured'):
            diags.append(dict(case_id=x['case_id'], variant=variant, label=x['label'], active=x['rule_active'],
                         **x[variant+'_diag'], doc_tokens=x['doc_tokens_'+variant], context_changed=x['context_changed']))
    di = pd.DataFrame(diags)
    csv(out/'retrieval_diagnostics.csv', di)
    s = di.query('label == 1 and evaluable').groupby('variant')[
        ['hit3', 'mrr', 'packed_visible', 'doc_tokens']].agg(['mean', 'count'])
    s.to_csv(out/'retrieval_summary.csv')
    figure(root/'figures/02_verifier_metrics.png',
           pd.DataFrame(metrics).query("cohort=='all'"), 'method', ['auc', 'ap'])
    return d


def operational_context_block(items, model, tok):
    """Only the deployed query and S1 context; no raw comparator, anchors or S2 diagnostics."""
    fixed = prompt(tok)
    doccap = 850
    codecap = 2048-sum(map(len, fixed))-1-doccap
    cases = []
    docs = []
    qs = []
    t0 = time.perf_counter()
    for k, rec, rr, q in items:
        clean = {'readme_base': rec['readme_base'],
                 'files_patch': data.usable(rec)}
        raw = r.code_query(clean, CFG)
        code = source_ids(tok, clean, codecap)
        sections = r.readme_sections(clean['readme_base'])
        require(sections and code, 'Evidence mismatch '+k)
        raw = raw or tok.decode(code)
        a = len(docs)
        docs.extend((s['heading']+'\n'+s['text'])[:CFG.max_doc_chars]
                    for s in sections)
        qs.append(r.INSTRUCTION+(q or raw)[:CFG.max_query_chars])
        cases.append((k, sections, raw, code, a, len(docs)))
    emb = model.encode(docs, batch_size=64, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False)
    qe = model.encode(qs, batch_size=64, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False)
    out = []
    for j, (k, sections, raw, code, a, b) in enumerate(cases):
        order = r.order(emb[a:b]@qe[j])
        d, used = pack_doc(tok, sections, order, raw, doccap)
        ids = fixed[0]+d+fixed[1]+code+fixed[2]
        require(d and len(ids) <= 2048, 'Context exceeded')
        out.append(dict(case_id=k, structured_ids=ids,
                   structured_sections=used))
    return out, time.perf_counter()-t0
