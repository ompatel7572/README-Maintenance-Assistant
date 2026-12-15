"""Research dashboard backed by original archived CSVs and figures (no recomputation of experiments)."""
import json
import pandas as pd
import streamlit as st
import altair as alt

PALETTE=['#137C80','#526A92','#C48C43','#8C9BAB','#9D6689']
LABELS={'tfidf':'TF-IDF + cosine','expert':'Numerical features','classical':'Combined classical','frozen_joint':'Frozen UniXcoder','code_only_r16':'Code-only LoRA r16','joint_r8':'Joint LoRA r8','joint_r16':'Joint LoRA r16','joint_r32':'Joint LoRA r32','hybrid':'Hybrid','zero_shot':'Zero-shot','s1_raw':'S1 · raw','s1_structured':'S1 · structured','s2_raw':'S2 · raw','s2_structured':'S2 · structured','s2_no_rule':'S2 · no rule','cheap':'Classical only','r1':'Hybrid only','proposed':'Proposed · 10%','raw':'Raw · 10%','unrestricted':'Unrestricted','structured_matched':'Structured · matched','raw_matched':'Raw · matched','unrestricted_matched_gate':'Unrestricted · matched gate','uncertainty':'Uncertainty routing'}

def bar(data,category,metric,title,fmt='.3f',domain=None):
    order=data[category].tolist()
    scale=alt.Scale(domain=domain) if domain else alt.Scale(zero=True)
    base=alt.Chart(data).encode(y=alt.Y(f'{category}:N',sort=order,title=None),x=alt.X(f'{metric}:Q',title=title,scale=scale),tooltip=[alt.Tooltip(f'{category}:N'),alt.Tooltip(f'{metric}:Q',format=fmt)])
    return (base.mark_bar(color=PALETTE[0],cornerRadiusEnd=3)+base.mark_text(align='left',dx=5,color='#172B3A').encode(text=alt.Text(f'{metric}:Q',format=fmt))).properties(height=max(150,len(data)*32),padding={'left':5,'right':45,'top':5,'bottom':5})

def show(chart): st.altair_chart(chart,use_container_width=True)

def table(df, filename):
    with st.expander('Source data · '+filename):
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button('Download source CSV',df.to_csv(index=False),filename,'text/csv',key='source_'+filename)

def figure(root, filename, caption):
    st.image(str(root/'figures'/filename),caption=caption,use_container_width=True)

def label(df, key):
    return df.assign(Method=df[key].map(lambda v: LABELS.get(v,v)))

def render_research(root):
    def read(path): return pd.read_csv(root/'results'/path)
    split=read('00_dataset/split_totals.csv'); rq1=read('01_screening/final_model_metrics.csv'); rq2=read('02_verification/verifier_metrics.csv'); rq3=read('03_cascade/final_test_metrics.csv'); cost=read('04_analysis/operational_summary.csv')
    p=rq3.set_index('method').loc['proposed']; r=rq3.set_index('method').loc['r1']; cost_by_method=cost.set_index('method'); summary=json.loads((root/'results/00_dataset/dataset_summary.json').read_text())
    a,b,d,e=st.columns(4)
    a.metric('Eligible PRs',f"{summary['eligible']:,}"); b.metric('Repositories',f"{summary['repos']:,}"); d.metric('False positives reduced',f"{p.relative_fp_reduction:.2%}"); e.metric('Measured speedup',f"{cost_by_method.loc['unrestricted','total_mean_seconds']/cost_by_method.loc['proposed','total_mean_seconds']:.2f}×")
    st.caption('Archived research results · development and retrospective test partitions are identified separately below.')
    tabs=st.tabs(['Dataset','RQ1 · Screening','RQ2 · Evidence','RQ3 · Selective policy','Computation'])
    with tabs[0]:
        st.subheader('Dataset construction')
        a,b,d=st.columns(3); a.metric('Raw records',f"{sum(summary['raw_counts'].values()):,}"); b.metric('Unique records',f"{summary['unique']:,}"); d.metric('Eligible records',f"{summary['eligible']:,}")
        ds=split.assign(negatives=split.N-split.positives).set_index('split').loc[['train','validation','test']].reset_index(); ds['Partition']=ds.split.map({'train':'Train','validation':'Development','test':'Test'})
        long=ds.melt(id_vars='Partition',value_vars=['positives','negatives'],var_name='Historical label',value_name='PRs')
        chart=alt.Chart(long).mark_bar().encode(x=alt.X('Partition:N',sort=['Train','Development','Test'],title=None),y='PRs:Q',color=alt.Color('Historical label:N',scale=alt.Scale(range=PALETTE[:2])),tooltip=['Partition','Historical label','PRs']).properties(height=280)
        show(chart); st.caption('Repository-disjoint partitions. Positive and negative counts are historical dataset labels.')
        table(split,'split_totals.csv')
        with st.expander('Additional dataset figures'):
            for f,cap in [('00_class_distribution.png','Class distribution'),('00_language_distribution.png','Language distribution'),('00_evidence_lengths.png','Evidence lengths')]: figure(root,f,cap)
    with tabs[1]:
        st.subheader('RQ1 · Complementary representations')
        best=rq1.set_index('model').loc['hybrid']; base=rq1.set_index('model').loc['classical']
        a,b,d=st.columns(3); a.metric('Hybrid ROC-AUC',f'{best.auc:.4f}'); b.metric('Classical ROC-AUC',f'{base.auc:.4f}'); d.metric('Hybrid average precision',f'{best.ap:.4f}')
        df=label(rq1.sort_values('auc',ascending=False),'model'); left,right=st.columns(2)
        with left: show(bar(df,'Method','auc','Development ROC-AUC',domain=[0,1.08]))
        with right: show(bar(df,'Method','ap','Development average precision',domain=[0,1.08]))
        boot=read('01_screening/repository_bootstrap.csv'); delta=boot[(boot.base=='classical')&(boot.method=='hybrid')&(boot.metric=='auc')].iloc[0]
        st.write(f'Hybrid minus classical ROC-AUC: **+{delta.delta:.4f}** (paired repository bootstrap 95% interval {delta.low:.4f} to {delta.high:.4f}).')
        st.caption('Development cohort: 4,127 PRs. Intervals are conditional on the fitted models.')
        table(rq1,'final_model_metrics.csv'); table(boot,'repository_bootstrap.csv')
        with st.expander('Original screening figures'):
            for f,cap in [('01_r1_models.png','Model comparison'),('01_cumulative_recall.png','Cumulative recall'),('01_fusion_sensitivity.png','Fusion sensitivity'),('01_feature_ablation.png','Feature ablation')]: figure(root,f,cap)
    with tabs[2]:
        st.subheader('RQ2 · Change-grounded evidence')
        d=rq2[rq2.cohort=='all'].copy(); dd=d.set_index('method'); a,b,c=st.columns(3); a.metric('S1 raw AUC',f"{dd.loc['s1_raw','auc']:.4f}"); b.metric('S1 structured AUC',f"{dd.loc['s1_structured','auc']:.4f}"); c.metric('S2 structured AUC',f"{dd.loc['s2_structured','auc']:.4f}")
        df=label(d,'method'); left,right=st.columns(2)
        with left: show(bar(df,'Method','auc','Development ROC-AUC',domain=[0,1.08]))
        with right: show(bar(df,'Method','ap','Development average precision',domain=[0,1.08]))
        st.write('S1 structural retrieval produces only a small aggregate improvement in ROC-AUC; S2 explicit rule conditioning underperforms S1.')
        st.caption('Matched development cohort: 3,260 PRs, excluding verifier checkpoint-selection cases.')
        table(rq2,'verifier_metrics.csv'); table(read('02_verification/verifier_bootstrap.csv'),'verifier_bootstrap.csv')
        with st.expander('Original verifier comparison'): figure(root,'02_verifier_metrics.png','Verifier metrics')
    with tabs[3]:
        st.subheader('RQ3 · Selective verification')
        a,b,d,e=st.columns(4); a.metric('False positives',f'{int(p.FP):,}',delta=f'{int(p.FP-r.FP):+d} vs hybrid',delta_color='inverse'); b.metric('Recall',f'{p.recall:.2%}',delta=f'{100*(p.recall-r.recall):+.2f} pp'); d.metric('Precision',f'{p.precision:.2%}',delta=f'{100*(p.precision-r.precision):+.2f} pp'); e.metric('Verifier calls',f'{int(p.calls):,}')
        df=label(rq3.set_index('method').loc[['cheap','r1','raw','proposed','unrestricted']].reset_index(),'method'); lft,rgt=st.columns(2)
        with lft: show(bar(df,'Method','FP','False positives (test) ',fmt='d'))
        with rgt: show(bar(df,'Method','recall','Recall (test)',fmt='.1%',domain=[0,1.12]))
        assess=json.loads((root/'results/03_cascade/recall_assessment.json').read_text()); st.caption(f"Retrospective test: {int(p.N):,} PRs. Recall objective {assess['absolute_goal']:.0%}; observed {assess['observed']:.2%}. The predefined recall-preservation criterion was not met.")
        st.subheader('Development budget sensitivity')
        budget=read('03_cascade/budget_sensitivity.csv'); left,right=st.columns(2)
        with left: show(alt.Chart(budget).mark_line(point=True,color=PALETTE[0]).encode(x=alt.X('budget:Q',axis=alt.Axis(format='%'),title='Budget'),y=alt.Y('FP:Q',title='False positives'),tooltip=['budget','FP','calls']).properties(height=250))
        with right: show(alt.Chart(budget).mark_line(point=True,color=PALETTE[1]).encode(x=alt.X('budget:Q',axis=alt.Axis(format='%'),title='Budget'),y=alt.Y('recall:Q',axis=alt.Axis(format='.1%'),scale=alt.Scale(domain=[.97,1]),title='Recall'),tooltip=['budget','recall','calls']).properties(height=250))
        st.caption('Development sensitivity study: policies calibrated separately by budget. Not a live budget control.')
        table(rq3,'final_test_metrics.csv'); table(budget,'budget_sensitivity.csv'); table(read('03_cascade/final_test_bootstrap.csv'),'final_test_bootstrap.csv')
        with st.expander('Original policy and budget figures'):
            for f,cap in [('03_nested_metrics.png','Nested calibration'),('03_test_fp.png','Test false positives'),('03_budget_recall.png','Budget vs recall'),('03_budget_fp_reduction.png','Budget vs false-positive reduction'),('03_budget_calls.png','Budget vs calls'),('03_matched_recall.png','Matched recall analysis')]: figure(root,f,cap)
    with tabs[4]:
        st.subheader('Measured computation')
        a,b,d=st.columns(3); a.metric('Selective runtime',f"{cost_by_method.loc['proposed','total_mean_seconds']:.1f} s"); b.metric('Unrestricted runtime',f"{cost_by_method.loc['unrestricted','total_mean_seconds']:.1f} s"); d.metric('Fewer verifier calls',f"{1-cost_by_method.loc['proposed','calls']/cost_by_method.loc['unrestricted','calls']:.2%}")
        df=label(cost,'method'); left,right=st.columns(2)
        with left: show(bar(df,'Method','total_mean_seconds','Mean runtime (seconds)',fmt='.1f'))
        with right: show(bar(df,'Method','calls','Verifier invocations',fmt='d'))
        st.caption('Archived measured operational timings on the retrospective cohort, not current portal request latency.')
        table(cost,'operational_summary.csv'); table(read('03_cascade/operational_timing.csv'),'operational_timing.csv')
        with st.expander('Original computation figure'): figure(root,'03_operational_cost.png','Measured computation')
