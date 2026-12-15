"""Development-only patch-rule adaptation of Lee et al. (ICSME 2025).
Observed declaration changes are candidates, not verified API changes.
"""
from __future__ import annotations
import argparse
import json
import re
import zipfile
import time
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import pandas as pd

README = re.compile(r'(^|/)readme(?:[._-]|$)', re.I)
HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')
SECRET = re.compile(
    r'password|passwd|secret|token|api[_-]?key|credential|private[_-]?key', re.I)
NAME = r'(?P<name>[A-Za-z_$][\w$]*)'
PATTERNS = {
    '.py': [('function', rf'(?:async\s+)?def\s+{NAME}\s*\([^\n]*\)\s*(?:->[^:]+)?\s*:'), ('class', rf'class\s+{NAME}(?:\s*\([^\n]*\))?\s*:')],
    '.js': [('function', rf'(?:(?:export|default|async)\s+)*function\s*\*?\s+{NAME}\s*\([^\n]*\)\s*\{{'), ('class', rf'(?:(?:export|default|abstract)\s+)*class\s+{NAME}(?:\s+[^{{]+)?\s*\{{')],
    '.go': [('function', rf'func\s+(?:\([^)]*\)\s+)?{NAME}\s*\([^\n]*\)[^{{]*\{{'), ('type', rf'type\s+{NAME}\s+(?:struct|interface)\s*\{{')],
    '.java': [('class', rf'(?:(?:public|protected|private|static|final|abstract|sealed)\s+)*(?:class|interface|enum)\s+{NAME}(?:\s+[^{{]+)?\s*\{{'), ('method', rf'(?:public|protected)\s+(?:(?:static|final|abstract|synchronized|native|default)\s+)*(?:[\w$.<>?,\[\]]+\s+){NAME}\s*\([^\n]*\)\s*(?:throws\s+[^{{;]+)?\s*[{{;]')],
    '.rs': [('function', rf'(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+{NAME}(?:<[^>]+>)?\s*\([^\n]*\)[^{{]*\{{')],
    '.rb': [('function', rf'def\s+(?:self\.)?{NAME}(?:\s*\([^\n]*\))?'), ('class', rf'class\s+{NAME}(?:\s*<\s*[\w:]+)?')],
}
for ext in ('.jsx', '.ts', '.tsx', '.mjs', '.cjs'):
    PATTERNS[ext] = PATTERNS['.js']
PATTERNS = {ext: [(k, re.compile(p)) for k, p in ps]
            for ext, ps in PATTERNS.items()}
CONFIG = {'.yaml', '.yml', '.toml', '.ini', '.cfg',
          '.conf', '.properties', '.json', '.env'}
SCALAR = re.compile(
    r'''["']?(?P<name>[A-Za-z_][\w.-]*)["']?\s*[:=]\s*(?P<value>[-+]?\d+(?:\.\d+)?|true|false|null|True|False|None)\s*,?''')
SOURCE = set(PATTERNS) | {'.c', '.h', '.cc', '.cpp', '.hpp', '.cs',
                          '.kt', '.scala', '.swift', '.php', '.sh', '.lua', '.sql', '.dart'}


@dataclass(frozen=True)
class Declaration:
    kind: str
    name: str
    text: str
    line: int


def category(path):
    p = path.replace('\\', '/').lower()
    parts = p.split('/')
    name = parts[-1]
    ext = Path(name).suffix
    if README.search(p) or ext in {'.md', '.rst', '.txt', '.adoc', '.asciidoc', '.rtf'} or set(parts[:-1]) & {'doc', 'docs', 'documentation'}:
        return 'documentation'
    if set(parts[:-1]) & {'test', 'tests', 'testing', 'spec', 'specs', 'fixtures', 'testdata', '__tests__', 'vendor', 'third_party', 'node_modules'} or re.search(r'(^test_|_test\.|\.test\.|\.spec\.|tests?\.[^.]+$)', name):
        return 'test_or_vendor'
    if ext in CONFIG or name in {'makefile', 'dockerfile', 'cmakelists.txt'}:
        return 'configuration'
    if ext in SOURCE:
        return 'source'
    return 'other'


def complete_hunks(patch):
    """Yield complete hunks only, with old/new line numbers."""
    active = False
    idx = 0
    for line in patch.splitlines():
        m = HUNK.match(line)
        if m:
            if active and (oc, nc) == (eo, en):
                yield idx, removed, added
            idx += 1
            old, new = int(m[1]), int(m[3])
            eo, en = int(m[2] or 1), int(m[4] or 1)
            oc = nc = 0
            removed = []
            added = []
            active = True
        elif active:
            if (oc, nc) == (eo, en):
                yield idx, removed, added
                active = False
                continue
            if line.startswith('-'):
                removed.append((old, line[1:]))
                old += 1
                oc += 1
            elif line.startswith('+'):
                added.append((new, line[1:]))
                new += 1
                nc += 1
            elif line.startswith(' '):
                old += 1
                new += 1
                oc += 1
                nc += 1
            elif not line.startswith('\\ No newline'):
                active = False
    if active and (oc, nc) == (eo, en):
        yield idx, removed, added


def declaration(path, line, num):
    text = line.strip()
    ext = Path(path.lower()).suffix
    if len(text) > 350:
        return None
    if ext in CONFIG:
        m = SCALAR.fullmatch(text)
        if m and not SECRET.search(m['name']):
            return Declaration('config', m['name'], f'{m["name"]}={m["value"]}', num)
    for kind, p in PATTERNS.get(ext, []):
        m = p.fullmatch(text)
        if m and not SECRET.search(m['name']):
            return Declaration(kind, m['name'], text, num)
    return None


def shape(d): return re.sub(
    r'(?<![\w$])'+re.escape(d.name)+r'(?![\w$])', '<NAME>', d.text, count=1)


def extract_rules(path, hunk, removed, added):
    old = [d for i, s in removed if (d := declaration(path, s, i))]
    new = [d for i, s in added if (d := declaration(path, s, i))]
    used_o = set()
    used_n = set()
    rules = []

    def emit(change, a, b):
        rules.append(dict(path=path, hunk=hunk, kind=(a or b).kind, change=change, old=asdict(
            a) if a else None, new=asdict(b) if b else None, status='patch_candidate'))

    def groups(ds, key, skip=()):
        out = defaultdict(list)
        for i, x in enumerate(ds):
            if i not in skip:
                out[key(x)].append(i)
        return out

    def key(x): return (x.kind, x.name)
    oi, nj = groups(old, key), groups(new, key)
    for k, ii in oi.items():
        jj = nj.get(k, [])
        if len(ii) == len(jj) == 1:
            i, j = ii[0], jj[0]
            a, b = old[i], new[j]
            used_o.add(i)
            used_n.add(j)
            if a.text != b.text:
                emit('modified_config' if a.kind ==
                     'config' else 'modified_declaration', a, b)
    # Same-shape rename candidates must also be unique on both sides.
    so = groups(old, lambda x: (x.kind, shape(x)), used_o)
    sn = groups(new, lambda x: (x.kind, shape(x)), used_n)
    for k, ii in so.items():
        jj = sn.get(k, [])
        if len(ii) == len(jj) == 1 and k[0] != 'config':
            i, j = ii[0], jj[0]
            a, b = old[i], new[j]
            if a.name != b.name and key(a) not in nj and key(b) not in oi:
                used_o.add(i)
                used_n.add(j)
                emit('possible_rename', a, b)
    for i, a in enumerate(old):
        if i not in used_o and key(a) not in nj:
            emit('removed_config' if a.kind ==
                 'config' else 'removed_declaration', a, None)
    for j, b in enumerate(new):
        if j not in used_n and key(b) not in oi:
            emit('added_config' if b.kind ==
                 'config' else 'added_declaration', None, b)
    return rules


def audit_record(rec, match_readme=True):
    patches = rec.get('files_patch') or {}
    paths = set(patches) | set(rec.get('files_changed') or [])
    cats = Counter(category(p)
                   for p in paths if isinstance(p, str) and not README.search(p))
    rules = []
    supported = bodies = complete = skipped_large = 0
    for p in sorted(x for x in paths if isinstance(x, str)):
        if category(p) not in {'source', 'configuration'} or Path(p.lower()).suffix not in set(PATTERNS) | CONFIG:
            continue
        supported += 1
        patch = patches.get(p)
        if not isinstance(patch, str) or not patch.strip():
            continue
        bodies += 1
        if len(patch) > 250_000:
            skipped_large += 1
            continue
        for h, o, n in complete_hunks(patch):
            complete += 1
            if len(o)+len(n) > 500:
                skipped_large += 1
                continue
            rules.extend(extract_rules(p, h, o, n))
    lines = str(rec.get('readme_base')
                or '').splitlines() if match_readme else []
    cache = {}
    names = {r[side]['name'] for r in rules for side in (
        'old', 'new') if r[side] and len(r[side]['name']) >= 3}
    simple = {n for n in names if re.fullmatch(r'[\w$]+', n)}
    index = defaultdict(list)
    if simple:
        for i, line in enumerate(lines, 1):
            for token in set(re.findall(r'[\w$]+', line)) & simple:
                index[token].append(i)
    for name in names-simple:
        rx = re.compile(r'(?<![\w$])'+re.escape(name)+r'(?![\w$])')
        index[name] = [i for i, line in enumerate(lines, 1) if rx.search(line)]
    for r in rules:
        for side in ('old', 'new'):
            r[side+'_readme_lines'] = index.get(r[side]
                                                ['name'], []) if r[side] else []
    counts = Counter(r['change'] for r in rules)
    matched = sum(bool(r['old_readme_lines']) for r in rules)
    return dict(supported_files=supported, patch_bodies=bodies, complete_hunks=complete, skipped_large_units=skipped_large, rule_count=len(rules), old_name_match_rules=matched, has_rule=bool(rules), has_old_match=bool(matched), **{f'n_{c}': counts[c] for c in ('modified_declaration', 'possible_rename', 'removed_declaration', 'added_declaration', 'modified_config', 'removed_config', 'added_config')}, **{f'files_{c}': cats[c] for c in ('source', 'configuration', 'documentation', 'test_or_vendor', 'other')}, rules=rules)
