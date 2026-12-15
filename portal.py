"""Presentation layer for the frozen README maintenance inference services."""
import json
from pathlib import Path
from urllib.parse import urlsplit
import requests
import pandas as pd
import streamlit as st
from research_dashboard import render_research, bar, show

ROOT = Path(__file__).resolve().parent
TITLE = 'README Maintenance Assistant'
MODES = ['CPU screening', 'Hybrid screening',
         'Selective batch (10%)', 'Deep single PR inspection']
MODE_NAMES = dict(zip(['cpu', 'hybrid', 'selective', 'deep'], MODES))
REASONS = {
    'below_screening_threshold': 'Below screening threshold',
    'screening_alert_retained': 'Screening alert retained',
    'verified_retained': 'Verification retained the alert',
    'verified_rejected': 'Verification rejected the alert',
    'missing_verification_evidence': 'Verification evidence unavailable — initial alert retained',
    'outside_verification_budget': 'Not selected within verification budget — initial alert retained',
}
EXPORT_COLUMNS = ['case_id', 'mode', 'classical_score', 'semantic_score', 'hybrid_score', 'screening_score', 'screening_threshold',
                  'screening_alert', 'verifier_score', 'maintenance_alert', 'verified', 'evidence_available', 'retrieval_mode', 'input_tokens', 'routing_reason']

st.set_page_config(page_title=TITLE, page_icon='📄', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1320px; padding-top: 2.25rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.24); border-radius: 12px; padding: 15px 17px;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.8rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
h1 {letter-spacing:-.045em;} h2,h3 {letter-spacing:-.025em;}
</style>''', unsafe_allow_html=True)

with st.sidebar:
    st.header('Workspace')
    page = st.radio(
        'Page', ['Analyze PRs', 'Research results'], label_visibility='collapsed')
    st.divider()
    st.subheader('Service connections')
    cpu = st.text_input('CPU API', 'http://127.0.0.1:8000')
    gpu = st.text_input('GPU API', 'http://127.0.0.1:8001')
    gpu_password = st.text_input('GPU API Password', type='password',
                                 help='For an authenticated ngrok tunnel. Leave blank for a local GPU service.')
    st.caption('CPU · classical model\n\nGPU · hybrid screening and verification')
    st.divider()
    st.caption('Research implementation · v1.0')

st.title(TITLE)
if page == 'Research results':
    st.caption(
        'Empirical evaluation · dataset, representations, evidence and computational efficiency')
    render_research(ROOT)
    st.stop()

st.caption(
    'Pull request analysis · hybrid screening · change-grounded verification')

with st.container(border=True):
    st.subheader('01  Configure analysis')
    mode = st.radio('Mode', MODES, horizontal=True)
    descriptions = {
        MODES[0]: 'TF-IDF and engineered features → classical classifier.',
        MODES[1]: 'Classical classifier (75%) + UniXcoder (25%).',
        MODES[2]: 'Hybrid screening → eligible cases ranked by screening score → verification of up to 10% of the batch.',
        MODES[3]: 'On-demand verification of a single eligible, above-threshold PR; separate from the 10% batch policy.',
    }
    st.caption(descriptions[mode])
    source = st.radio('Input', [
                      'Example excerpts', 'JSON / JSONL upload', 'GitHub PR URLs'], horizontal=True)
    records, urls = [], []
    input_error = None
    try:
        if source == 'Example excerpts':
            examples = [json.loads(x) for x in (
                ROOT/'examples/prs.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]

            def label(
                i): return f"{examples[i]['repo_name']} #{examples[i]['pr_number']}"
            if mode == MODES[3]:
                choices = [st.selectbox('Archived PR example', range(
                    len(examples)), format_func=label)]
            else:
                choices = st.multiselect('Archived PR examples', range(
                    len(examples)), default=[0], format_func=label)
            records = [examples[i] for i in choices]
            st.caption(
                'Bundled illustrative excerpts with partial metadata and patches.')
        elif source == 'JSON / JSONL upload':
            upload = st.file_uploader('Upload PR data', type=['json', 'jsonl'])
            if upload:
                text = upload.getvalue().decode('utf-8-sig')
                records = [json.loads(x) for x in text.splitlines() if x.strip(
                )] if upload.name.lower().endswith('.jsonl') else json.loads(text)
                records = records if isinstance(records, list) else [records]
                if not all(isinstance(r, dict) for r in records):
                    raise ValueError('Each record must be a PR object.')
        else:
            urls = [x.strip() for x in st.text_area('One GitHub PR URL per line',
                                                    placeholder='https://github.com/owner/repository/pull/123').splitlines() if x.strip()]
        n = len(records)+len(urls)
        if n > 1000 or len(urls) > 20:
            raise ValueError(
                'Maximum 1,000 PRs or 20 live GitHub URLs per request.')
        if mode == MODES[3] and n > 1:
            raise ValueError('Deep inspection accepts exactly one PR.')
    except (ValueError, UnicodeError, TypeError) as exc:
        input_error = str(exc)
        n = 0
        st.error(input_error)
    if mode == MODES[2]:
        st.caption(f'{n} selected · maximum {n//10} verifier calls')
    run = st.button('Analyze', type='primary', disabled=bool(
        input_error or not n), use_container_width=True)

if run:
    st.session_state.pop('output', None)
    try:
        service = cpu if mode == MODES[0] else gpu
        service = service.strip().rstrip('/')
        parsed = urlsplit(service)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError(
                'Enter a valid service base URL without embedded credentials or query parameters.')
        if parsed.scheme != 'https' and parsed.hostname not in ('localhost', '127.0.0.1', '::1'):
            raise ValueError('Remote API connections require HTTPS.')
        endpoint = '/v1/analyze/batch' if mode == MODES[2] else '/v1/analyze' if mode == MODES[3] else '/v1/screen'
        with st.spinner('Analyzing pull requests…'):
            r = requests.post(service+endpoint, json={'records': records, 'urls': urls}, auth=(
                'docsync', gpu_password) if mode != MODES[0] and gpu_password else None, timeout=900, allow_redirects=False)
            if not 200 <= r.status_code < 300:
                if r.status_code == 401:
                    raise ValueError(
                        'GPU authentication failed. Check the tunnel password.')
                try:
                    detail = r.json().get('detail', f'HTTP {r.status_code}')
                except ValueError:
                    detail = f'HTTP {r.status_code}'
                raise ValueError(str(detail))
            d = r.json()
            if not isinstance(d, dict) or not d.get('results'):
                raise ValueError('The service returned no prediction records.')
            st.session_state.output = d
    except (requests.RequestException, ValueError, TypeError) as exc:
        st.error(f'Analysis failed: {exc}')

if 'output' not in st.session_state:
    st.info('Choose a mode and input to begin analysis.')
    st.stop()

d = st.session_state.output
rows = d['results']
table = pd.DataFrame(rows)
st.subheader('02  Analysis overview')
st.caption(
    f"Results · {MODE_NAMES.get(d['mode'],d['mode'])} · {d['policy_note']}")
if MODE_NAMES.get(d['mode']) != mode:
    st.info(
        'Showing the previous analysis. Click Analyze to run the newly selected mode.')
a, b, c, e = st.columns(4)
a.metric('PRs screened', d['count'])
b.metric('Verified', d['verified'])
c.metric('Final alerts', d['alerts'])
e.metric('Inference time', f"{d['runtime_seconds']:.2f} s")
initial = int(table['screening_alert'].sum())
final = int(table['maintenance_alert'].sum())
rejected = int((table['screening_alert'] & ~table['maintenance_alert']).sum())
left, right = st.columns([1, 1])
with left:
    with st.container(border=True):
        st.markdown('**Alert disposition**')
        show(bar(pd.DataFrame({'Stage': ['Initial screening', 'Final decision'], 'Alerts': [
             initial, final]}), 'Stage', 'Alerts', 'PR alerts', fmt='d'))
        st.caption(f'{rejected} initial alert(s) rejected by verification.')
with right:
    with st.container(border=True):
        st.markdown('**Verification usage**')
        cap = int(d['budget_cap'])
        used = int(d['verified'])
        st.progress(
            used/max(1, int(d['count'])), text=f"{used} of {d['count']} PRs verified · {100*used/max(1,d['count']):.1f}%")
        st.write(f'Budget cap: **{cap}**' if d['mode'] ==
                 'selective' else 'On-demand verification' if d['mode'] == 'deep' else 'Screening-only mode')
        st.caption(
            f"{d['count']-used} PRs completed without verifier invocation.")
        st.caption(
            'Runtime reported by the inference engine; excludes network and GitHub retrieval.')

st.subheader('03  Prediction results')
cols = [c for c in EXPORT_COLUMNS if c in table.columns]
visible = [c for c in ['case_id', 'classical_score', 'semantic_score', 'hybrid_score',
                       'verifier_score', 'screening_alert', 'maintenance_alert', 'verified', 'routing_reason'] if c in table]
display = table[visible].copy()
display['routing_reason'] = display['routing_reason'].map(
    lambda r: REASONS.get(r, r))
column_config = {c: st.column_config.NumberColumn(label, format='%.4f') for c, label in [(
    'classical_score', 'Classical'), ('semantic_score', 'UniXcoder'), ('hybrid_score', 'Hybrid'), ('verifier_score', 'Qwen')] if c in visible}
column_config.update({'case_id': 'Pull request', 'screening_alert': 'Initial alert',
                     'maintenance_alert': 'Final alert', 'verified': 'Verified', 'routing_reason': 'Decision reason'})
st.dataframe(display, hide_index=True, use_container_width=True,
             column_config=column_config)
ex1, ex2 = st.columns(2)
ex1.download_button('Export JSON · full evidence', json.dumps(d, indent=2, ensure_ascii=False),
                    'readme_maintenance_results.json', 'application/json', use_container_width=True)
ex2.download_button('Export CSV · prediction table', table[cols].to_csv(
    index=False), 'readme_maintenance_results.csv', 'text/csv', use_container_width=True)

st.subheader('04  PR inspection')
idx = st.selectbox('Pull request', range(len(
    rows)), format_func=lambda i: rows[i]['case_id'], key='pr_'+str(d['mode'])+'_'+str(len(rows)))
x = rows[idx]
score_items = [('Classical', x.get('classical_score')), ('UniXcoder', x.get(
    'semantic_score')), ('Hybrid', x.get('hybrid_score')), ('Qwen verifier', x.get('verifier_score'))]
score_cols = st.columns(4)
for col, (name, score) in zip(score_cols, score_items):
    col.metric(name, '—' if score is None else f'{score:.4f}')
with st.container(border=True):
    p, q, r = st.columns(3)
    with p:
        st.markdown('**1 · Initial screening**')
        st.write('Maintenance alert' if x['screening_alert'] else 'No alert')
        st.caption(
            f"Score {x['screening_score']:.4f} · gate {x['screening_threshold']:.4f}")
    with q:
        st.markdown('**2 · Verification**')
        st.write('Invoked' if x['verified'] else 'Not invoked')
        if x['verified']:
            frozen = json.loads((ROOT/'results/03_cascade/frozen_policy.json').read_text(
                encoding='utf-8'))['policies']['proposed']
            st.caption(
                f"Score {x['verifier_score']:.4f} · threshold {frozen['t3']:.4f}")
        else:
            st.caption('Screening decision retained')
    with r:
        st.markdown('**3 · Final decision**')
        if x['maintenance_alert']:
            st.warning('Maintenance alert')
        else:
            st.success('No maintenance alert')
    st.caption(REASONS.get(x['routing_reason'], x['routing_reason']))
    scores = pd.DataFrame([{'Model': k, 'Score': v}
                          for k, v in score_items if v is not None])
    show(bar(scores, 'Model', 'Score', 'Model score', domain=[0, 1.08]))

st.subheader('05  Evidence explorer')
rules = x.get('candidate_rules') or []
sections = x.get('retrieved_sections') or []
a, b, c = st.columns(3)
a.metric('Candidate rules', len(rules))
b.metric('README sections', len(sections))
c.metric('Verifier input tokens', x.get('input_tokens', '—'))
if x.get('retrieval_mode'):
    st.caption('Retrieval strategy: '+{'structured': 'Change-grounded structural retrieval',
               'raw_fallback': 'Raw-patch fallback'}.get(x['retrieval_mode'], x['retrieval_mode']))
if not x['verified']:
    st.info('No verifier evidence retrieved for this PR. ' +
            REASONS.get(x['routing_reason'], ''))
else:
    rule_tab, section_tab = st.tabs(['Structural changes', 'Retrieved README'])
    with rule_tab:
        if not rules:
            st.caption(
                'No candidate structural changes extracted; raw-patch retrieval used.')
        for i, rule in enumerate(rules, 1):
            old = rule.get('old') or {}
            new = rule.get('new') or {}
            name = new.get('name') or old.get(
                'name') or rule.get('kind', 'Change')
            with st.expander(f"{i}. {name} · {rule.get('change','').replace('_',' ')}", expanded=i == 1):
                st.caption(
                    f"{rule.get('path','')} · hunk {rule.get('hunk','—')}")
                lft, rgt = st.columns(2)
                lft.markdown('**Before**')
                lft.code(old.get('text') or '(not present)', language=None)
                rgt.markdown('**After**')
                rgt.code(new.get('text') or '(not present)', language=None)
    with section_tab:
        if not sections:
            st.caption('No sections returned.')
        for i, sec in enumerate(sections, 1):
            with st.expander(f"{i}. {sec.get('heading','README')} · lines {sec.get('excerpt_start','—')}–{sec.get('packed_end','—')}", expanded=i == 1):
                st.code(sec.get('text', ''),
                        language='markdown', wrap_lines=True)
with st.expander('Input provenance'):
    provenance = x.get('provenance')
    if isinstance(provenance, (dict, list)):
        st.json(provenance)
    else:
        st.write(provenance or 'Not supplied')
