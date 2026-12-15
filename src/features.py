"""CoCC-inspired patch/README proxies, recovered from historical feature definitions; corrected markers."""
import re
import json
from pathlib import Path
import numpy as np
MAX_FILES = 35
MAX_PATCH_CHARS = 16000
TOP_CODE_FILES = 3
PER_FILE_CODE_CHARS = 450
MAX_CODE_CHARS = 1500
MAX_README_CHARS = 12000
# original model feature extraction
README_RE = re.compile(r'(^|/)readme(?:[._-]|$)', re.I)
ELIGIBILITY_README_RE = re.compile(
    r'(^|/)readme(?:\.|$)', re.I)  # original manifest rule
MASK_README = re.compile(r'\bread[ -]?me(?:\.[a-z0-9_.-]+)?\b', re.I)


def record_eligibility(rec, label):
    base = rec.get('readme_base')
    has_readme = isinstance(base, str) and bool(base.strip())
    patches = rec.get('files_patch') or {}
    if not isinstance(patches, dict):
        patches = {}
    has_other_patch = any(isinstance(path, str)
                          and not ELIGIBILITY_README_RE.search(path)
                          and isinstance(diff, str) and bool(diff.strip())
                          for path, diff in patches.items())
    changed = rec.get('files_changed') or []
    if not isinstance(changed, list):
        changed = []
    readme_in_list = any(isinstance(path, str) and ELIGIBILITY_README_RE.search(path)
                         for path in changed)
    eligible = has_readme and has_other_patch and (
        label == 1 or not readme_in_list)
    return bool(eligible), bool(has_readme), bool(has_other_patch), bool(readme_in_list)


def pr_text(rec):
    raw = str(rec.get('pr_title') or '') + ' ' + \
        str(rec.get('pr_description') or '')
    raw = MASK_README.sub(' ', raw[:1600].lower())
    return re.sub(r'https?://\S+', ' URL ', raw)


def patch_to_tokens(patch, max_output_chars=PER_FILE_CODE_CHARS):
    out, used = [], 0
    for line in patch.splitlines():
        if line.startswith(('+++', '---')):
            continue
        if line.startswith(('+', '-')):
            s = ('added ' if line[0] == '+' else 'removed ') + line[1:260]
            out.append(s)
            used += len(s)
            if used >= max_output_chars:
                break
    return ' '.join(out)[:max_output_chars]


def non_readme_patches(rec):
    patches = rec.get('files_patch') or {}
    if not isinstance(patches, dict):
        return []
    entries = [(path, txt) for path, txt in patches.items()
               if isinstance(path, str) and isinstance(txt, str)
               and not README_RE.search(path)]
    entries.sort(key=lambda item: item[0])
    if MAX_FILES > 0:
        entries = entries[:MAX_FILES]
    valid = []
    for path, patch in entries:
        patch = patch[:MAX_PATCH_CHARS] if MAX_PATCH_CHARS > 0 else patch
        if ('\n+' in patch or '\n-' in patch or patch.startswith(('+', '-'))):
            valid.append((path, patch))
    valid.sort(key=lambda item: (-len(item[1]), item[0]))
    if TOP_CODE_FILES > 0:
        valid = valid[:TOP_CODE_FILES]
    return valid


def extract_code(rec):
    # File basenames (not full repository paths); same extraction as reference.
    chunks = [Path(path).name + ' ' + patch_to_tokens(patch)
              for path, patch in non_readme_patches(rec)]
    joined = ' '.join(chunks)
    return joined[:MAX_CODE_CHARS] if MAX_CODE_CHARS > 0 else joined


def extract_diff_sides(rec):
    removed, added = [], []
    used_m = used_p = 0
    max_len = MAX_CODE_CHARS if MAX_CODE_CHARS > 0 else 10**12
    for path, patch in non_readme_patches(rec):
        for line in patch.splitlines():
            if line.startswith(('+++', '---')):
                continue
            if line.startswith('+') and used_p < max_len:
                value = line[1:260]
                added.append(value)
                used_p += len(value) + 1
            elif line.startswith('-') and used_m < max_len:
                value = line[1:260]
                removed.append(value)
                used_m += len(value) + 1
            if used_p >= max_len and used_m >= max_len:
                break
    return ' '.join(removed)[:max_len], ' '.join(added)[:max_len]


def cosine_rowwise(a, b):
    # Default TF-IDF L2 normalization -> dot product is cosine similarity.
    return np.asarray(a.multiply(b).sum(axis=1)).ravel().astype(np.float32)


SIM_NAMES = ['cos_pr_readme', 'cos_code_readme', 'cos_pr_code',
             'cos_removed_readme', 'cos_added_readme', 'removed_minus_added_similarity']


# 06 — CoCC expert feature family: code, README, relations (local, no external .py)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+\S")
CAMEL_RE = re.compile(r"([a-z])([A-Z])")


def word_set(text):
    text = CAMEL_RE.sub(r"\1 \2", str(text or ""))
    return {word.lower() for word in WORD_RE.findall(text)}


def features_from_text(old, new, readme):
    old, new, readme = str(old or ""), str(new or ""), str(readme or "")
    ot, nt, rt = word_set(old), word_set(new), word_set(readme)
    no, nn, nr = len(WORD_RE.findall(old)), len(
        WORD_RE.findall(new)), len(WORD_RE.findall(readme))
    old_only = len(ot - nt)
    new_only = len(nt - ot)
    # (a) Change characteristics; diff lines are NOT full before/after code.
    code = [np.log1p(no), np.log1p(nn),
            (nn-no) / max(nn+no, 1),
            np.log1p(len(ot)), np.log1p(len(nt)),
            np.log1p(old_only), np.log1p(new_only),
            int(bool(re.search(r"\b(?:if|for|while|return|throw|catch|try)\b", new))),
            int(bool(re.search(r"\b(?:if|for|while|return|throw|catch|try)\b", old)))]
    # (b) Documentation characteristics; README already truncated in Stage 1.
    low = readme.lower()
    docs = [np.log1p(nr), np.log1p(readme.count("\n")+1),
            np.log1p(len(HEADING_RE.findall(readme))),
            np.log1p(readme.count("```")), np.log1p(readme.count("`")),
            int("todo" in low or "fixme" in low),
            int(bool(re.search(r"\b(?:install|setup|usage|configuration|config)\b", low))),
            int(bool(re.search(r"\b(?:version|release|deprecated)\b", low)))]
    # (c) Lexical code--documentation relationship; normalized counts.
    overlap_old, overlap_new = len(ot & rt), len(nt & rt)
    old_overlap = overlap_old/max(1, len(ot))
    new_overlap = overlap_new/max(1, len(nt))
    old_jaccard = overlap_old/max(1, len(ot | rt))
    new_jaccard = overlap_new/max(1, len(nt | rt))
    relations = [old_overlap, new_overlap, old_overlap-new_overlap,
                 abs(old_overlap-new_overlap),
                 old_jaccard, new_jaccard,
                 old_jaccard-new_jaccard,
                 abs(old_jaccard-new_jaccard),
                 (overlap_old-overlap_new)/max(1, len(rt)),
                 abs(overlap_old-overlap_new)/max(1, len(rt))]
    return code, docs, relations


CODE_NAMES = ['old_diff_tokens', 'new_diff_tokens', 'diff_token_net_ratio',
              'old_unique_terms', 'new_unique_terms', 'removed_only_terms',
              'added_only_terms', 'new_control_flow_term', 'old_control_flow_term']
DOC_NAMES = ['readme_tokens', 'readme_lines', 'readme_headings', 'readme_fences',
             'readme_backticks', 'readme_todo', 'readme_setup_terms', 'readme_version_terms']
REL_NAMES = ['old_token_overlap', 'new_token_overlap', 'signed_overlap_change',
             'absolute_overlap_change', 'old_jaccard', 'new_jaccard',
             'signed_jaccard_change', 'absolute_jaccard_change',
             'signed_common_token_change', 'absolute_common_token_change']


# 07 — CoCC statement-change/proxy features (raw PR patches only)
# Language-agnostic regexes are approximations, not AST or ChangeDistiller output.
STATEMENT_PATTERNS = {
    'if': re.compile(r'^\s*if\b', re.I),
    'else_if': re.compile(r'^\s*(?:else\s+if\b|elif\b)', re.I),
    'for': re.compile(r'^\s*(?:for\b|foreach\b)', re.I),
    'while': re.compile(r'^\s*(?:while\b|do\s*\{)', re.I),
    'catch': re.compile(r'^\s*(?:catch\b|except\b)', re.I),
    'try': re.compile(r'^\s*try\b', re.I),
    'throw': re.compile(r'^\s*(?:throw\b|raise\b)', re.I),
    'return': re.compile(r'^\s*return\b', re.I),
    'declaration': re.compile(r'^\s*(?:const\b|let\b|var\b|int\b|float\b|double\b|boolean\b|bool\b|String\b|auto\b)', re.I),
    'invocation': re.compile(r'^\s*(?!if\b|for\b|while\b|catch\b|try\b|return\b|def\b|function\b)[\w.]+\s*\(', re.I),
}
SIGNATURE_RE = re.compile(r'\b(?:def|function)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)|'
                          r'\b(?:public|private|protected|static|final|async)\s+(?:\w+[<>,\[\]]*\s+)*([A-Za-z_]\w*)\s*\(([^)]*)\)')
SOURCE_EXTENSIONS = {'.py', '.java', '.js', '.jsx', '.ts', '.tsx', '.go', '.rs', '.c', '.cpp',
                     '.cc', '.cxx', '.h', '.hpp', '.cs', '.rb', '.kt', '.swift', '.php', '.scala', '.dart'}
PATCH_NAMES = ['added_lines', 'removed_lines', 'net_changed_ratio', 'changed_hunk_count',
               'code_file_count', 'code_source_file_count', 'source_patch_available',
               'candidate_method_rename', 'candidate_parameter_change'] + \
    [f'{direction}_{cat}_lines' for direction in (
        'added', 'removed') for cat in STATEMENT_PATTERNS]
PATCH_NAMES += [f'paired_add_remove_{cat}_proxy' for cat in STATEMENT_PATTERNS]
PATCH_NAMES += ['context_lines', 'old_hunk_code_chars', 'new_hunk_code_chars']

# Use ONLY selected non-README patches, consistent with the existing baseline representation.


def patch_feature_record(rec):
    pairs = non_readme_patches(rec)
    plus, minus, context = [], [], []
    nhunks = 0
    source_count = 0
    for path, patch in pairs:
        if Path(path).suffix.lower() in SOURCE_EXTENSIONS:
            source_count += 1
        for line in patch.splitlines():
            if line.startswith('@@'):
                nhunks += 1
            elif line.startswith('+++') or line.startswith('---'):
                continue
            elif line.startswith('+'):
                plus.append(line[1:260])
            elif line.startswith('-'):
                minus.append(line[1:260])
            elif line.startswith(' '):
                context.append(line[1:260])
    old_context = ('\n'.join(context[:35] + minus[:70]))[:1900]
    new_context = ('\n'.join(context[:35] + plus[:70]))[:1900]

    def signatures(lines):
        d = {}
        for line in lines:
            for m in SIGNATURE_RE.finditer(line):
                d[m.group(1) or m.group(3)] = (m.group(2) or m.group(4) or '')
        return d
    old_sig, new_sig = signatures(minus), signatures(plus)
    renamed = int(
        bool(old_sig and new_sig and set(old_sig).isdisjoint(new_sig)))
    param_changed = int(any(old_sig[k] != new_sig[k]
                        for k in old_sig.keys() & new_sig.keys()))
    nt = len(plus)+len(minus)
    nums = [np.log1p(len(plus)), np.log1p(len(minus)),
            (len(plus)-len(minus))/max(1, nt), np.log1p(nhunks),
            np.log1p(len(pairs)), np.log1p(
                source_count), int(source_count > 0),
            renamed, param_changed]
    counts = []
    for lines in (plus, minus):
        by_category = {name: sum(bool(pattern.search(line)) for line in lines)
                       for name, pattern in STATEMENT_PATTERNS.items()}
        counts.append(by_category)
        for name in STATEMENT_PATTERNS:
            nums.append(np.log1p(by_category[name]))
    # A paired addition/deletion is only a coarse candidate for an update; not an AST update.
    for name in STATEMENT_PATTERNS:
        nums.append(np.log1p(min(counts[0][name], counts[1][name])))
    nums.extend([np.log1p(len(context)), np.log1p(
        len(old_context)), np.log1p(len(new_context))])
    assert len(nums) == len(PATCH_NAMES)
    return nums, old_context, new_context


# 04 — Original README evidence selection (no labels, no historical patch)
# 09 — Label-free README section selection. Only old README + PR/code query; no labels.
HEADING = re.compile(r'(?m)^\s{0,3}#{1,6}\s+\S')
TOK_RE = re.compile(r'[A-Za-z][A-Za-z0-9_]{1,}')


def lexical_tokens(x):
    return [t.lower() for t in TOK_RE.findall(str(x or ''))]


def chunks_of_readme(txt, chunk_lines=48):
    lines = str(txt or '').splitlines()
    if not lines:
        return ['']
    starts = {0}
    fence = False
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith('```') or s.startswith('~~~'):
            fence = not fence
        elif not fence and HEADING.match(line):
            starts.add(i)
    cuts = sorted(starts)+[len(lines)]
    chunks = []
    for s, e in zip(cuts[:-1], cuts[1:]):
        for x in range(s, e, chunk_lines):
            chunks.append('\n'.join(lines[x:min(x+chunk_lines, e)]))
    return chunks or [txt]


def select_evidence_section(readme, query):
    chunks = chunks_of_readme(readme)
    query_tokens = set(lexical_tokens(query)[:130])
    query_tokens -= {'added', 'removed', 'readme', 'file', 'change'}
    if not query_tokens:
        return chunks[0][:2400]
    scored = []
    for i, c in enumerate(chunks):
        ct = set(lexical_tokens(c))
        overlap = sum(1 for t in query_tokens if t in ct)
        scored.append((overlap/max(1, len(query_tokens))**0.5, -i, i))
    j = max(scored)[2]
    return chunks[j][:2400]


MARKER_NAMES = ['has_todo', 'has_fixme',
                'has_version', 'has_bug', 'abs_diff_cosine']
FAMILIES = {'code': CODE_NAMES, 'readme': DOC_NAMES, 'similarity': SIM_NAMES,
            'relationship': REL_NAMES, 'patch': PATCH_NAMES, 'marker': MARKER_NAMES}
NAMES = [n for ns in FAMILIES.values() for n in ns]


def marker_values(readme, sim):
    return [int(bool(re.search(r'\b'+w+r'\b', readme, re.I))) for w in ('todo', 'fixme', 'version', 'bug')]+[abs(float(sim[3]-sim[4]))]
