"""Monte Carlo illustration and recorded-data checks for the support-gap note.

This is a population control with known predictors, not another model-fitting run.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'gap_theory_results'
OUT.mkdir(exist_ok=True)
SEED, REPS, TARGET = 20261209, 5000, 2.4
NS = (30, 60, 100, 300, 1000, 3000, 10000)
rng = np.random.default_rng(SEED)
records=[]
for N in NS:
    stats={kind:dict(local=[],shared=[],errors=[],variances=[])
           for kind in ('fixed_scale','variance_one')}
    for offset in range(0,REPS,128):
        X=rng.uniform(-1,1,size=(min(128,REPS-offset),N))
        pos=np.maximum(X,0)
        prefix=pos.cumsum(1)
        top=np.sort(pos,axis=1)[:,::-1].cumsum(1)
        for kind in stats:
            a=1. if kind=='fixed_scale' else np.sqrt(3/N)
            theta=TARGET/a
            feasible=pos.sum(1)>=theta
            local=(top[feasible]<theta).sum(1)+1
            shared=(prefix[feasible]<theta).sum(1)+1
            assert np.all(local<=shared)
            assert np.all(local>=np.ceil(theta))
            stats[kind]['local'].extend(local.tolist())
            stats[kind]['shared'].extend(shared.tolist())
            k=int(np.ceil(.95*N))
            stats[kind]['errors'].extend((a*X[:,k:].sum(1))**2)
            stats[kind]['variances'].extend(a*X.sum(1))
    for kind, s in stats.items():
        a=1. if kind=='fixed_scale' else np.sqrt(3/N)
        theta=TARGET/a
        local=np.array(s['local'])
        shared=np.array(s['shared'])
        cumulative=np.bincount(shared,minlength=N+1).cumsum()
        k_shared=int(np.searchsorted(cumulative,np.ceil(.95*len(shared))))
        k_global=int(np.ceil(.95*N))
        records.append(dict(N=N,kind=kind,target=TARGET,theta=theta,
            feasibility=len(local)/REPS,mean_local=float(local.mean()),
            local_standard_error=float(local.std(ddof=1)/np.sqrt(len(local))),
            shared_local_95_width=k_shared,exact_global_005_width=k_global,
            true_output_variance=a*a*N/3,
            asymptotic_local=3. if kind=='fixed_scale' else theta,
            asymptotic_shared_local=np.nan if kind=='fixed_scale' else 4*theta,
            measured_global_relative_mse=float(np.mean(s['errors'])/(a*a*N/3)),
            analytic_global_relative_mse=(N-k_global)/N))
    print('Checked N=',N,flush=True)
df=pd.DataFrame(records)
df.to_csv(OUT/'population_control.csv',index=False)

# The reuse inequalities hold exactly for empirical probabilities as well.
metrics=pd.read_csv(ROOT/'reuse_results/metrics.csv')
diag=pd.read_csv(ROOT/'reuse_results/diagnostics.csv')
KEY=['dataset','seed','N','model','target']
test=metrics[metrics.split=='test']
check=diag.merge(test,on=KEY)
checked=0
for _,row in check.iterrows():
    if row.nfeasible==0 or not np.isfinite(row.test_event_coverage):
        continue
    alpha=row.test_event_coverage
    missed=row.m*(1-alpha)
    assert 1-row.test_support_containment<=missed+1e-10
    assert 1-row.test_capacity_at_event95<=1-row.test_support_containment+1e-10
    assert row.train_event95_k+1e-10>=alpha*alpha*row.effective
    checked+=1
verification=dict(seed=SEED,repetitions=REPS,target=TARGET,
    uniform_input='iid Uniform[-1,1]',Ns=NS,
    scales=dict(fixed_scale='1',variance_one='sqrt(3/N)'),
    recorded_shared_subset_checks=checked,
    inequalities=['capacity failure <= support-containment failure <= omitted participation mass',
                  'shared subset size >= event coverage squared times effective pool'],
    note='Shared-local widths are Monte Carlo quantiles for a fixed prefix; global widths are exact population values.')
sign_N=10000
sign_local=int(np.ceil(TARGET*np.sqrt(sign_N)))
sign_feasibility=float(binom.sf(sign_local-1,sign_N,.5))
sign_shared=next(k for k in range(sign_local,sign_N+1)
                 if binom.sf(sign_local-1,k,.5)/sign_feasibility>=.95)
assert binom.sf(sign_local-1,sign_shared-1,.5)/sign_feasibility<.95
sign_control=dict(N=sign_N,target=TARGET,output_variance=1,
                  exact_local_support=sign_local,binomial_shared_95_width=sign_shared,
                  exact_global_005_width=int(np.ceil(.95*sign_N)))
verification['sign_input_control']=sign_control
(OUT/'verification.json').write_text(json.dumps(verification,indent=2))
report=['BOUNDED LOCAL/GLOBAL SEPARATION: POPULATION CONTROL',
        '5000 independent vectors per N, seed 20261209, target 2.4.',
        'No fitting or test-set subset selection. Uniform independent coordinates.',
        'Local mean conditions on full-list feasibility.',
        'Shared-local width is the smallest fixed prefix covering 95% of feasible rows, estimated by Monte Carlo.',
        'All deterministic feature subsets of the same size have the same population law.',
        'Global width is exact for 5% relative population MSE and unrestricted reconstruction.',
        '',df.round(5).to_string(index=False),'',
        f'Checked shared-coverage inequalities on {checked} recorded feasible support populations.',
        'EXACT SIGN-INPUT CONTROL (independent +/-1 inputs, coefficient 1/sqrt(N)):',
        json.dumps(sign_control,indent=2),
        'The constant-scale target has limiting local count floor(2.4)+1=3.',
        'At variance-one scale, mean local / theta -> 1 and shared-local width / theta -> 4.',
        'Convergence of the shared 95% quantile includes a finite-sample margin above its leading asymptotic.',
        'The Gaussian experiments have a different candidate distribution; these controls establish a mechanism, not a numerical fit.']
(OUT/'report.txt').write_text('\n'.join(report))
print('\n'.join(report))

fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for axis,kind,title in zip(axes,('fixed_scale','variance_one'),('Fixed per-feature scale','Output variance fixed at one')):
    g=df[df.kind==kind]
    axis.loglog(g.N,g.mean_local,'o-',label='Mean local support')
    axis.loglog(g.N,g.shared_local_95_width,'s-',label='Shared local target, 95% coverage')
    axis.loglog(g.N,g.exact_global_005_width,'^-',label='Exact global width, 5% MSE')
    if kind=='variance_one':
        axis.loglog(g.N,g.theta,'--',color='gray',lw=1,label='Local leading asymptotic')
    axis.set(xlabel='Ambient width N',ylabel='Feature count',title=title)
    axis.spines[['top','right']].set_visible(False)
    axis.legend(frameon=False,fontsize=6.5)
fig.savefig(OUT/'support_gap.pdf')
fig.savefig(OUT/'support_gap.png',dpi=170)
plt.close(fig)
