"""Report reuse concentration, held-out coverage, and width prediction controls."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'reuse_results'
KEY = ['dataset','seed','N','model']
CELL = ['dataset','model','N']
metrics = pd.read_csv(OUT/'metrics.csv')
diag = pd.read_csv(OUT/'diagnostics.csv')
frequencies = pd.read_csv(OUT/'frequencies.csv')
coverage = pd.read_csv(OUT/'coverage.csv')
global_curves = pd.read_csv(ROOT/'results/curves.csv')
selected = pd.read_csv(ROOT/'results/selected.csv')
for frame in (metrics,diag,frequencies,coverage):
    frame['target'] = frame.target.astype(str)


def partial_rank(x, y, controls):
    design = np.column_stack([np.ones(len(x))]+[rankdata(c) for c in controls])
    rx, ry = rankdata(x), rankdata(y)
    rx = rx-design@np.linalg.lstsq(design,rx,rcond=None)[0]
    ry = ry-design@np.linalg.lstsq(design,ry,rcond=None)[0]
    return float(np.corrcoef(rx,ry)[0,1])


# Prospective reuse summaries: measured on training rows, not the test rows used
# for final fidelity. Keep cells with >=90 feasible rows across three splits on
# both train and test, matching the earlier descriptive support reliability filter.
train = metrics[metrics.split=='train']
test = metrics[metrics.split=='test']
predictions, correlations, cells_all = [], [], []
for target in metrics.target.unique():
    train_target = train[train.target==target]
    test_target = test[test.target==target][KEY+['nfeasible']].rename(columns={'nfeasible':'test_nfeasible'})
    for epsilon in (.01,.05,.10,.25):
        paired = selected[selected.epsilon==epsilon].merge(train_target,on=KEY).merge(test_target,on=KEY)
        cell = paired.groupby(CELL).agg(m=('m','mean'), effective=('effective','mean'),
                   reuse=('reuse','mean'), jaccard=('jaccard','mean'), k=('k','mean'),
                   nfeasible=('nfeasible','sum'),test_nfeasible=('test_nfeasible','sum')).reset_index()
        cell = cell[(cell.nfeasible>=90)&(cell.test_nfeasible>=90)].copy()
        cell['target'], cell['epsilon'] = target, epsilon
        cells_all.append(cell)
        for scope, g in [('all',cell),('full',cell[cell.N==cell.groupby('dataset').N.transform('max')])]:
            for proxy in ('m','effective','reuse','jaccard'):
                correlations.append(dict(target=target,epsilon=epsilon,scope=scope,proxy=proxy,cells=len(g),
                    spearman=float(spearmanr(g[proxy],g.k).statistic),
                    partial_N=partial_rank(g[proxy],g.k,[g.N]),
                    partial_N_m=partial_rank(g[proxy],g.k,[g.N,g.m]) if proxy!='m' else np.nan))
        if target!='2' or epsilon!=.05:
            continue
        # Leave each entire dataset out. Ridge alpha=1 fixed in advance;
        # no model or regularization selection on held-out datasets.
        features = dict(width_only=['N'],width_and_m=['N','m'],
                        width_and_reuse_pool=['N','effective'],
                        width_m_reuse_pool=['N','m','effective'])
        for heldout in cell.dataset.unique():
            fit = cell[cell.dataset!=heldout]
            evaluate = cell[cell.dataset==heldout]
            for method, cols in features.items():
                estimator = make_pipeline(StandardScaler(),Ridge(alpha=1))
                estimator.fit(np.log(fit[cols]),np.log(fit.k))
                predicted = np.clip(np.exp(estimator.predict(np.log(evaluate[cols]))),1,evaluate.N)
                for (_,row), k_hat in zip(evaluate.iterrows(),predicted):
                    predictions.append(dict(dataset=row.dataset,model=row.model,N=row.N,method=method,
                        observed_k=row.k,predicted_k=k_hat,absolute_error=abs(k_hat-row.k),
                        fractional_absolute_error=abs(k_hat-row.k)/row.N))
cell_results = pd.concat(cells_all,ignore_index=True)
cell_results.to_csv(OUT/'prospective_cell_metrics.csv',index=False)
correlations = pd.DataFrame(correlations)
correlations.to_csv(OUT/'prospective_correlations.csv',index=False)
predictions = pd.DataFrame(predictions)
predictions.to_csv(OUT/'leave_dataset_out_predictions.csv',index=False)
cv = predictions.groupby('method')[['absolute_error','fractional_absolute_error']].mean()
cv.to_csv(OUT/'leave_dataset_out_summary.csv')
cv_by_data = predictions.groupby(['dataset','method'])[['absolute_error','fractional_absolute_error']].mean()
cv_by_data.to_csv(OUT/'leave_dataset_out_by_dataset.csv')

# Compare ranking paths using validation selection separately for each path.
ranking_rows, equal_budget = [], []
for keys,g in global_curves.groupby(KEY+['ranking']):
    meta = dict(zip(KEY+['ranking'],keys))
    for epsilon in (.01,.05,.10,.25):
        best = g[g.val_nmse<=epsilon].sort_values(['k','val_nmse']).iloc[0]
        ranking_rows.append(dict(**meta,epsilon=epsilon,k=best.k,
                                 test_nmse=best.test_nmse,test_pass=best.test_nmse<=epsilon))
    for fraction in (.25,.5,.75):
        budget = max(1,int(np.ceil(meta['N']*fraction)))
        k = g.loc[g.k<=budget,'k'].max()
        best = g[g.k==k].sort_values('val_nmse').iloc[0]
        equal_budget.append(dict(**meta,fraction=fraction,k=k,test_nmse=best.test_nmse))
ranking_rows = pd.DataFrame(ranking_rows)
ranking_rows.to_csv(OUT/'ranking_comparison.csv',index=False)
equal_budget = pd.DataFrame(equal_budget)
equal_budget.to_csv(OUT/'equal_budget_comparison.csv',index=False)
ranking_summary = ranking_rows[ranking_rows.epsilon==.05].groupby('ranking')[['k','test_nmse','test_pass']].mean()
widths = ranking_rows[ranking_rows.epsilon==.05].pivot(index=KEY,columns='ranking',values='k')
ranking_wins = dict(reuse_beats_random=int((widths.local_frequency<widths.random).sum()),
                    reuse_ties_random=int((widths.local_frequency==widths.random).sum()),
                    reuse_loses_random=int((widths.local_frequency>widths.random).sum()),
                    reuse_beats_shap=int((widths.local_frequency<widths.mean_abs_shap).sum()),
                    reuse_ties_shap=int((widths.local_frequency==widths.mean_abs_shap).sum()),
                    reuse_loses_shap=int((widths.local_frequency>widths.mean_abs_shap).sum()))

# Full-width table for the primary target. Counts are split averages, not unions
# across different fitted models. Effective pool D is a concentration index.
full_test = test[(test.target=='2') & (test.N==test.groupby('dataset').N.transform('max'))]
table = full_test.groupby(['dataset','model']).agg(
    m=('m','mean'),effective_pool=('effective','mean'),reuse_fraction=('reuse','mean'),
    jaccard=('jaccard','mean'),observed_union=('union','mean')).reset_index()
d = diag[(diag.target=='2')&(diag.N==diag.groupby('dataset').N.transform('max'))]
table = table.merge(d.groupby(['dataset','model'])[['train_event95_k','test_event_coverage',
    'test_support_containment','test_capacity_at_event95','val_capacity95_k',
    'test_capacity_at_val95','global_budget_k','global_budget_test_nmse']].mean().reset_index(),on=['dataset','model'])
g = selected[(selected.epsilon==.05)&(selected.N==selected.groupby('dataset').N.transform('max'))]
table = table.merge(g.groupby(['dataset','model']).k.mean().rename('selected_global_k').reset_index(),on=['dataset','model'])
table.to_csv(OUT/'full_width_reuse.csv',index=False)

lines = ['FEATURE REUSE FOLLOW-UP','',
    'All 81 reference models were refit; their fixed-target support counts, feasibility, and',
    'test logit variance were checked against the previous experiment. No new global models',
    'were fit: the earlier held-out reconstruction curves are reused.',
    '',
    'DEFINITIONS',
    'p_j = fraction of feasible rows whose minimal local support selects j.',
    'm = sum p_j. Effective pool D = (sum p_j)^2 / sum p_j^2.',
    'D=2 if the same two features always suffice; D=60 if two-feature supports use all',
    '60 features equally. D is not the number in the observed union or a pruning guarantee.',
    'Reuse fraction m/D = E|S(X) intersect S(Xprime)| / E|S(X)|, for independent empirical draws.',
    'It is a ratio of expectations, not an average Jaccard score.',
    'For shared subset coverage we rank features by TRAINING selection frequency.',
    'Event95 keeps 95% of training selection events; Capacity95 chooses on validation the',
    'fewest ranked features reaching the local target on >=95% of feasible validation rows.',
    'Both are tested on held-out rows. Covering a local target is not full prediction fidelity.',
    '',
    'FULL-WIDTH MODELS, TARGET 2, GLOBAL TOLERANCE 0.05',table.round(4).to_string(index=False),
    '', 'PROSPECTIVE CORRELATIONS (reuse measured on TRAINING rows; split-averaged cells)',
    correlations[(correlations.target=='2')&(correlations.epsilon==.05)].round(4).to_string(index=False),
    '', 'LEAVE-ONE-DATASET-OUT GLOBAL WIDTH PREDICTION',
    'Models predict log global width with fixed Ridge(alpha=1) on log features.',
    'Training data are the other two datasets; predictions clipped to [1,N].',
    'Errors use the heuristic validation-selected global widths, not true optimal widths.',
    cv.round(4).to_string(), '',cv_by_data.round(4).to_string(),
    '', 'FEATURE RANKING: SEPARATE VALIDATION-SELECTED WIDTHS AT 5% TOLERANCE',
    ranking_summary.round(4).to_string(),json.dumps(ranking_wins,indent=2),
    '', 'EQUAL FEATURE BUDGETS: MEAN TEST NORMALIZED MSE',
    equal_budget.groupby(['fraction','ranking']).test_nmse.mean().round(4).to_string(),
    '', 'LIMITATIONS',
    'Only three datasets, three related model configurations, and overlapping random splits.',
    'Partial rank correlations are descriptive; no p-values or independence claim.',
    'The leave-dataset-out check has only three dataset folds and no nested tuning.',
    'Global widths are limited-search estimates, often equal to N because no smaller tested candidate passed.',
    'Positive local supports can miss weak, negative, or redundant features important for full fidelity.',
    'Target and tolerance sensitivity are recorded in prospective_correlations.csv.',
    'abs2 is a diagnostic using absolute attributions, not the original positive-only minimum support.',
]
(OUT/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))

# Standalone figure: all proxies are training summaries; local coverage and global
# fidelity curves are test statistics of training-ranked shared subsets.
fig,ax = plt.subplots(2,2,figsize=(10,8),layout='constrained')
colors = dict(breast_cancer='#1c4e80',digits_ge5='#b35806',independent60='#388657')
markers = dict(logistic='o',xgb_fixed='s',xgb_scaled='^')
c = cell_results[(cell_results.target=='2')&(cell_results.epsilon==.05)]
c = c[c.N==c.groupby('dataset').N.transform('max')]
for _,row in c.iterrows():
    for axis,proxy in [(ax[0,0],'m'),(ax[0,1],'effective')]:
        axis.scatter(row[proxy],row.k,color=colors[row.dataset],marker=markers[row.model],s=65)
ax[0,0].set(xlabel='Training mean local support',ylabel='Selected global width',title='Mean local support')
ax[0,1].set(xlabel='Training effective feature pool D',ylabel='Selected global width',title='Feature reuse concentration')
for dataset,color in colors.items():
    f=coverage[(coverage.dataset==dataset)&(coverage.model=='logistic')&(coverage.target=='2')]
    f=f[f.N==f.N.max()]
    grid=np.linspace(0,1,101)
    values=[np.interp(grid,g.k/g.N,g.test_capacity) for _,g in f.groupby('seed')]
    ax[1,0].plot(grid,np.mean(values,axis=0),color=color,label=dataset)
    f=global_curves[(global_curves.dataset==dataset)&(global_curves.model=='logistic')&
                    (global_curves.ranking=='local_frequency')]
    f=f[f.N==f.N.max()]
    values=[np.interp(grid,g.k/g.N,g.test_nmse) for _,g in f.groupby('seed')]
    ax[1,1].plot(grid,np.mean(values,axis=0),color=color,label=dataset)
ax[1,0].axhline(.95,color='gray',ls=':',lw=1)
ax[1,1].axhline(.05,color='gray',ls=':',lw=1)
ax[1,0].set(xlabel='Shared features retained / N',ylabel='Fraction of feasible test rows reaching target',
            title='Shared local capacity, logistic models',ylim=(0,1.04))
ax[1,1].set(xlabel='Shared features retained / N',ylabel='Test normalized logit MSE',
            title='Global fidelity, same feature ranking',ylim=(0,1.15))
handles=[Line2D([],[],marker='o',color=v,linestyle='',label=k) for k,v in colors.items()]
handles += [Line2D([],[],marker=v,color='black',linestyle='',label=k) for k,v in markers.items()]
ax[0,0].legend(handles=handles,fontsize=6,frameon=False,loc='upper left')
ax[1,0].legend(fontsize=7,frameon=False,loc='lower right')
for axis in ax.flat:
    axis.spines[['top','right']].set_visible(False)
    axis.title.set_fontsize(10)
fig.savefig(OUT/'feature_reuse.pdf')
fig.savefig(OUT/'feature_reuse.png',dpi=170)
plt.close(fig)
