import re
import hashlib
import numpy as np
README = re.compile(r'(^|/)readme(?:[._-]|$)', re.I)
ROOT_README = re.compile(r'^readme(?:[._-]|$)', re.I)
MASK = re.compile(r'\bread[ -]?me(?:\.[a-z0-9_.-]+)?\b', re.I)
DOC = re.compile(
    r'(^|/)(readme[^/]*|docs?|documentation|changelog[^/]*|changes\.txt|release[-_ ]?notes[^/]*)(/|$)|\.(md|markdown|rst|adoc|asciidoc|mdx)$', re.I)
# Narrow diagnostic heuristic, not gold labels or a leakage classifier.
CUE = re.compile(
    r'\b(?:updat\w*|edit\w*|chang\w*|fix\w*|add\w*|revis\w*)\b.{0,35}\b(?:docs?|documentation|changelog)\b|\b(?:docs?|documentation|changelog)\b.{0,35}\b(?:updat\w*|edit\w*|chang\w*|fix\w*|add\w*|revis\w*)\b', re.I | re.S)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()


def cid(repo, pr): return str(repo).strip().lower()+'#'+str(int(pr))


def r1_pairs(row):
    p = row.get('files_patch') or {}
    if not isinstance(p, dict):
        return []
    entries = sorted((k, v) for k, v in p.items() if isinstance(
        k, str) and isinstance(v, str) and not README.search(k))[:35]
    valid = []
    for k, v in entries:
        v = v[:16000]
        if '\n+' in v or '\n-' in v or v.startswith(('+', '-')):
            valid.append((k, v))
    return sorted(valid, key=lambda a: (-len(a[1]), a[0]))[:3]


def row_audit(row):
    pairs = r1_pairs(row)
    txt = (str(row.get('pr_title') or '')+' ' +
           str(row.get('pr_description') or ''))[:1600].lower()
    masked = re.sub(r'https?://\S+', ' URL ', MASK.sub(' ', txt))
    commits = row.get('files_changed_commits')
    msgs = row.get('commit_comments')
    valid = isinstance(commits, list) and all(isinstance(
        c, list) and all(isinstance(x, str) for x in c) for c in commits)
    c = [{x.replace('\\', '/') for x in paths}
         for paths in commits] if valid else []
    hits = [i for i, paths in enumerate(c) if any(
        ROOT_README.search(x) for x in paths)]
    # Treat list order as supplied, not verified Git chronology. Exclude the README-edit commit itself from earlier set.
    last = hits[-1] if hits else None
    before = set().union(*c[:last]) if last is not None else set()
    later = set().union(*c[last+1:]) if last is not None else set()
    at = c[last] if last is not None else set()
    used = {k.replace('\\', '/') for k, _ in pairs}
    return dict(r1_selected_files=len(pairs), r1_selected_other_doc=any(DOC.search(k.replace('\\', '/')) for k, _ in pairs),
                r1_selected_readme_like=any(README.search(
                    k.replace('\\', '/')) for k, _ in pairs),
                r1_source_readme_mention=any(MASK.search(
                    k) or MASK.search(v) for k, v in pairs),
                pr_readme_mention_before_mask=bool(MASK.search(txt)), pr_readme_mention_after_mask=bool(MASK.search(masked)),
                pr_doc_edit_cue_after_mask=bool(CUE.search(masked)), commit_list_valid=valid,
                commit_count=len(c), commit_messages_count=len(msgs) if isinstance(msgs, list) else -1,
                listed_root_readme_commit=bool(hits), listed_root_readme_commit_count=len(hits),
                listed_after_last_readme=(
                    len(c)-last-1) if last is not None else np.nan,
                selected_path_only_at_or_after_last_readme=bool(
                    used & ((at | later)-before)) if last is not None else np.nan,
                selected_path_only_after_last_readme=bool(used & (later-(before | at))) if last is not None else np.nan)
