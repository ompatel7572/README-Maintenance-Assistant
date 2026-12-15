"""E3: fixed-S1 downstream evidence ablation.
Uses the E2C query builders and historical R2 packing and calibration algorithms.
Development only; no training, no held-out scoring.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import Counter
import argparse
import hashlib
import json
import re
import time
import zipfile
import numpy as np
import pandas as pd

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
INSTRUCTION = "Represent this sentence for searching relevant passages: "
RAW = ("prepared-data-augmented.jsonl",
       "negative-prepared-data-augmented.jsonl")
README_PATH = re.compile(r"(^|/)readme(?:[._-]|$)", re.I)
README_MENTION = re.compile(r"\bread[ -]?me(?:\.[a-z0-9_.-]+)?\b", re.I)
WORD = re.compile(r"[a-z0-9]{2,}")


@dataclass(frozen=True)
class RetrievalConfig:
    max_patch_chars: int = 16000
    max_files: int = 35
    max_code_files: int = 3
    per_file_chars: int = 450
    max_code_context_chars: int = 1500
    max_query_chars: int = 1300
    max_doc_chars: int = 1900
    max_seq_length: int = 384
    max_rules: int = 8
    pack_chars: int = 2400
    top_sections: int = 3
    rrf_k: int = 60
    block_size: int = 16
    batch_size: int = 64
    bootstrap: int = 2000
    seed: int = 42

# Original R2 raw-query and packing helpers; unchanged logic.


def normalize(text: str) -> str:
    text = README_MENTION.sub(' ', str(text or ''))
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'[_/\\.\-]+', ' ', text)
    return re.sub(r'\s+', ' ', text).lower()


def tokens(text: str) -> list[str]:
    return WORD.findall(normalize(text))


def code_query(rec: dict, conf: RetrievalConfig) -> str:
    patches = rec.get('files_patch') or {}
    if not isinstance(patches, dict):
        return ''
    entries = [(path, patch[:conf.max_patch_chars]) for path, patch in patches.items()
               if isinstance(path, str) and isinstance(patch, str) and not README_PATH.search(path)]
    entries = sorted(entries, key=lambda x: x[0])[:conf.max_files]
    entries = sorted(
        entries, key=lambda x: (-len(x[1]), x[0]))[:conf.max_code_files]
    output = []
    for path, patch in entries:
        taken = []
        nchars = 0
        for line in patch.splitlines():
            if line.startswith(('+++', '---')):
                continue
            if line.startswith('+') or line.startswith('-'):
                part = ('added ' if line[0] == '+' else 'removed ')+line[1:260]
                taken.append(part)
                nchars += len(part)
                if nchars >= conf.per_file_chars:
                    break
        if taken:
            output.append(Path(path).name+' ' + ' '.join(taken)
                          [:conf.per_file_chars])
    return ' '.join(output)[:conf.max_code_context_chars]


def pack_section_window(sec, query, char_cap=2400):
    """Return a query-guided contiguous original excerpt and original 1-index line range."""
    txt = sec['text']
    lines = txt.splitlines()
    base = sec['start_line']
    if len(txt) <= char_cap:
        return {'text': txt, 'excerpt_start_line': base, 'excerpt_end_line': sec['end_line'], 'truncated': False}
    terms = set(tokens(query))
    term_count = Counter(tokens(query))
    scores = []
    for idx, line in enumerate(lines):
        lt = set(tokens(line))
        score = sum(min(term_count.get(t, 0), 2) for t in lt & terms)
        # modest emphasis on Markdown commands, code blocks, paths, and headings
        score += .2*int(('`' in line)
                        or line.lstrip().startswith(('#', '- ', '* ')))
        scores.append(score)
    best = 0
    bestscore = -1e10
    for start in range(len(lines)):
        stop = start
        size = 0
        sc = 0.
        while stop < len(lines) and size+len(lines[stop])+1 <= char_cap:
            sc += scores[stop]
            size += len(lines[stop])+1
            stop += 1
        if stop == start:
            continue
        avg = sc/max(1, stop-start)**.3
        if avg > bestscore:
            bestscore = avg
            best = start
    end = best
    size = 0
    while end < len(lines) and size+len(lines[end])+1 <= char_cap:
        size += len(lines[end])+1
        end += 1
    if end == best:  # a single very long line
        return {'text': lines[best][:char_cap], 'excerpt_start_line': base+best,
                'excerpt_end_line': base+best, 'truncated': True}
    return {'text': '\n'.join(lines[best:end]), 'excerpt_start_line': base+best,
            'excerpt_end_line': base+end-1, 'truncated': True}


# Structured query construction. Never use README anchors, labels or prediction outcomes.
PRIORITY = {'modified_declaration': 0, 'modified_configuration': 0,
            'possible_rename': 1, 'removed_declaration': 2, 'removed_configuration': 2,
            'added_declaration': 3, 'added_configuration': 3}


def structured_query(rules, cfg):
    """Use observed old/new declaration text, not invented semantics or confirmed API claims."""
    ordered = sorted(rules, key=lambda r: (PRIORITY.get(r['change'], 9), r['path'], r['hunk'],
                                           (r.get('old') or r.get('new') or {}).get('line', 0)))
    # Give diverse files representation within each priority level.
    selected, seen, count = [], set(), 0
    for priority in sorted({PRIORITY.get(r['change'], 9) for r in ordered}):
        group = [r for r in ordered if PRIORITY.get(
            r['change'], 9) == priority]
        by_file = {}
        for r in group:
            by_file.setdefault(r['path'], []).append(r)
        while any(by_file.values()):
            for queue in by_file.values():
                if not queue:
                    continue
                r = queue.pop(0)
                old = (r.get('old') or {}).get('text', '')
                new = (r.get('new') or {}).get('text', '')
                if not (old or new):
                    continue
                text = f"{r['change'].replace('_',' ')} in {Path(r['path']).name}:"
                if old:
                    text += f" previous {old};"
                if new:
                    text += f" current {new};"
                text = ' '.join(text.split())
                if text in seen:
                    continue
                if count >= cfg.max_rules:
                    return '\n'.join(selected)
                if len('\n'.join(selected+[text])) > cfg.max_query_chars:
                    continue
                selected.append(text)
                seen.add(text)
                count += 1
    return '\n'.join(selected)


def order(scores):
    return np.argsort(-np.asarray(scores), kind='stable')


def require(ok, message):
    if not ok:
        raise ValueError(message)


ATX = re.compile(r'^\s{0,3}#{1,6}\s+\S')
SETEXT = re.compile(r'^\s{0,3}(?:={3,}|-{3,})\s*$')
CODE_FENCE = re.compile(r'^\s{0,3}(`{3,}|~{3,})')


def readme_sections(base: str, lines_per_chunk: int = 45) -> list[dict]:
    """Preserve old README text and 1-index inclusive line coordinates; heading/fence aware."""
    lines = str(base or '').splitlines()
    if not lines:
        return []
    starts = {0}
    active_fence = None
    for i, line in enumerate(lines):
        match = CODE_FENCE.match(line)
        if match:
            delim = match.group(1)
            if active_fence is None:
                active_fence = delim[0]
            elif active_fence == delim[0]:
                active_fence = None
            continue
        if active_fence is not None:
            continue
        if ATX.match(line):
            starts.add(i)
        elif i > 0 and SETEXT.match(line) and lines[i-1].strip() and len(lines[i-1]) < 130:
            starts.add(i-1)
    cuts = sorted(starts)+[len(lines)]
    result = []
    for s, e in zip(cuts[:-1], cuts[1:]):
        heading = lines[s].strip()[:180] if ATX.match(lines[s]) or (
            s+1 < e and SETEXT.match(lines[s+1])) else '(preamble/continuation)'
        for a in range(s, e, lines_per_chunk):
            b = min(a+lines_per_chunk, e)
            result.append({'section_id': len(result), 'start_line': a+1, 'end_line': b,
                           'heading': heading, 'text': '\n'.join(lines[a:b])})
    require((result[0]['start_line'] == 1 and result[-1]['end_line'] == len(lines)),
            "Research invariant: result[0]['start_line'] == 1 and result[-1]['end_line'] == len(lines)")
    for i in range(1, len(result)):
        require((result[i-1]['end_line']+1 == result[i]['start_line']),
                "Research invariant: result[i - 1]['end_line'] + 1 == result[i]['start_line']")
    return result
