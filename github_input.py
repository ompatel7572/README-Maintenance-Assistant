"""Read-only GitHub adapter. Never uses the current README as a fallback."""
import os
import re
import requests
import base64
PAT = re.compile(
    r'https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)/?$')


def fetch_pr(url):
    m = PAT.fullmatch(url.strip())
    if not m:
        raise ValueError(
            'Enter a public https://github.com/OWNER/REPO/pull/NUMBER URL')
    owner, repo, num = m.groups()
    if owner in ('.', '..') or repo in ('.', '..'):
        raise ValueError('Invalid repository path')
    base = f'https://api.github.com/repos/{owner}/{repo}'
    headers = {'Accept': 'application/vnd.github+json',
               'User-Agent': 'DocSync-research-demo'}
    if os.getenv('GITHUB_TOKEN'):
        headers['Authorization'] = 'Bearer '+os.environ['GITHUB_TOKEN']

    def get(path, params=None):
        r = requests.get(base+path, headers=headers,
                         params=params, timeout=30, allow_redirects=False)
        if r.status_code != 200:
            raise ValueError(
                f'GitHub request failed ({r.status_code}); use archived JSON if unavailable')
        return r.json()
    p = get('/pulls/'+num)
    sha = p['base']['sha']
    head = p['head']['sha']
    # Use merge base when available for alignment with the PR diff; fail rather than use current README.
    comparison = get('/compare/'+sha+'...'+head)
    original = comparison['merge_base_commit']['sha']
    doc = get('/readme', {'ref': original})
    if doc.get('encoding') != 'base64':
        raise ValueError('Unsupported README response encoding')
    readme = base64.b64decode(doc['content']).decode('utf-8', errors='replace')
    files = []
    for page in range(1, 31):
        a = get('/pulls/'+num+'/files', {'per_page': 100, 'page': page})
        files.extend(a)
        if len(a) < 100:
            break
    if len(files) != p['changed_files']:
        raise ValueError('Incomplete GitHub changed-file enumeration')
    patches = {x['filename']: x['patch']
               for x in files if isinstance(x.get('patch'), str)}
    return dict(repo_name=f'{owner}/{repo}', pr_number=int(num), pr_title=p.get('title'), pr_description=p.get('body'), readme_base=readme, files_changed=[x['filename'] for x in files], files_patch=patches, provenance={'source': 'live GitHub PR snapshot; not identical to historical dataset construction', 'base_sha': sha, 'head_sha': head, 'readme_sha': original, 'readme_path': doc.get('path'), 'missing_patches': len(files)-len(patches), 'warning': 'GitHub patches may be truncated; live PR metadata may change.'})
