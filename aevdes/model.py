"""Grouped AV scoring and portable coefficient serialization."""
import numpy as np
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

LABELS = ('label_03', 'label_04', 'label_05')
KEYS = ('audio', 'adv', 'local_all', 'local_mean')
DIMS = (88, 6, 18, 6)
CS = (0.1, 1., 10., 100.)
THRESHOLDS = np.arange(1, 20) / 20
W = np.array([[.5, 0, .5, 0], [0, .75, 0, .25], [.5, 0, .5, 0]])


def scores(y,p,np):
    from sklearn.metrics import f1_score,average_precision_score,accuracy_score
    y=np.asarray(y,dtype=np.int64)
    p=np.asarray(p,dtype=np.float64)
    if y.shape!=p.shape or y.ndim!=2 or y.shape[1]!=3 or not np.isfinite(p).all():
        raise RuntimeError(f'Bad metric dimensions: {y.shape}/{p.shape}')
    pred=(p>=.5).astype(int)
    aps=[];per={}
    for j,k in enumerate(LABELS):
        pos=int(y[:,j].sum())
        ap=float(average_precision_score(y[:,j],p[:,j])) if 0<pos<len(y) else None
        if ap is not None:aps.append(ap)
        tp=int(((y[:,j]==1)&(pred[:,j]==1)).sum())
        fp=int(((y[:,j]==0)&(pred[:,j]==1)).sum())
        fn=int(((y[:,j]==1)&(pred[:,j]==0)).sum())
        per[k]={'f1':float(f1_score(y[:,j],pred[:,j],zero_division=0)),
                'AP':ap,'TP':tp,'FP':fp,'FN':fn,'positives':pos}
    return {'exact_match':float(accuracy_score(y,pred)),
            'micro_f1':float(f1_score(y,pred,average='micro',zero_division=0)),
            'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'mAP':float(np.mean(aps)) if aps else None,'per_label':per,'n':len(y)}


def fit_predict(blocks,y,fit,iv,c):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    a=[];b=[]
    for x in blocks:
        scaler=StandardScaler().fit(x[fit]); d=np.sqrt(x.shape[1])
        a.append(np.clip(scaler.transform(x[fit]),-10,10)/d)
        b.append(np.clip(scaler.transform(x[iv]),-10,10)/d)
    a=np.concatenate(a,axis=1);b=np.concatenate(b,axis=1)
    yy=y[fit]; probs=[]
    for j in range(3):
        n=yy[:,j].sum()
        if n==0 or n==len(fit):
            # Defensive fallback only for an inner fold with one label class.
            probs.append(np.full(len(iv),(n+1)/(len(fit)+2)));continue
        w=max(1.,min(4.,(len(fit)-n)/n))
        clf=LogisticRegression(C=c,solver='lbfgs',max_iter=2000,random_state=1)
        clf.fit(a,yy[:,j],sample_weight=np.where(yy[:,j]==1,w,1.))
        probs.append(clf.predict_proba(b)[:,1])
    return np.stack(probs,axis=1)


def predict_split(x,y,fit,iv,c):
    # Impute per training split only. Never fit medians on inner/outer holdout.
    if np.isnan(x).any():
        z=x.copy();med=np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in z[fit].T]); bad=~np.isfinite(z);z=np.where(bad,med[None,:],z)
    else:z=x
    return fit_predict([z],y,fit,iv,c)


def get_thresholds(y,p):
    from sklearn.metrics import f1_score
    # Inner OOF only. Prefer threshold closest to .5 if tied.
    return np.asarray([max(THRESHOLDS,key=lambda t:(f1_score(y[:,j],p[:,j]>=t,zero_division=0),-abs(t-.5))) for j in range(3)])


def metrics(y,p,threshold=.5):
    from sklearn.metrics import f1_score,accuracy_score
    m=scores(y,p,np); pred=p>=threshold
    m['macro_f1']=float(f1_score(y,pred,average='macro',zero_division=0));m['micro_f1']=float(f1_score(y,pred,average='micro',zero_division=0));m['exact_match']=float(accuracy_score(y,pred))
    for j,k in enumerate(LABELS):
        v=m['per_label'][k];v.update(f1=float(f1_score(y[:,j],pred[:,j],zero_division=0)),TP=int(np.sum((y[:,j]==1)&pred[:,j])),FP=int(np.sum((y[:,j]==0)&pred[:,j])),FN=int(np.sum((y[:,j]==1)&~pred[:,j])))
    return m


def component(ctx,x,fit,iv,splits):
    y=ctx['y'];g=ctx['groups'];cand=[]
    for c in CS:
        p=np.full((len(fit),3),np.nan)
        for a,b in splits:
            if set(g[fit[a]])&set(g[fit[b]]):raise RuntimeError('Inner group overlap')
            p[b]=predict_split(x,y,fit[a],fit[b],c)
        if not np.isfinite(p).all():raise RuntimeError('Incomplete inner OOF')
        score=scores(y[fit],p,np)['mAP']
        if score is None:raise RuntimeError('Undefined inner mAP')
        cand.append((score,c,p))
    score,c,p=max(cand,key=lambda t:(t[0],-t[1]))
    return p,predict_split(x,y,fit,iv,c),dict(C=c,inner_mAP=score)


def fit_block(x,y,c):
    x=np.asarray(x)
    if x.dtype not in (np.dtype('float32'),np.dtype('float64')):raise ValueError('Unexpected feature dtype')
    if np.isinf(x).any():raise ValueError('Infinite feature')
    med=np.array([np.median(a[np.isfinite(a)]) if np.isfinite(a).any() else 0. for a in x.T])
    # Match predict: no imputation/cast for complete matrices.
    z=np.where(np.isfinite(x),x,med) if np.isnan(x).any() else x
    scaler=StandardScaler().fit(z)
    a=np.clip(scaler.transform(z),-10,10)/np.sqrt(x.shape[1])
    co=[];inter=[];weights=[];coef_dtype=None
    for j in range(3):
        n=int(y[:,j].sum())
        if n==0 or n==len(y):raise RuntimeError('Full TRAIN missing label class')
        w=max(1.,min(4.,(len(y)-n)/n));clf=LogisticRegression(C=c,solver='lbfgs',max_iter=2000,random_state=1)
        clf.fit(a,y[:,j],sample_weight=np.where(y[:,j]==1,w,1.))
        co.append(clf.coef_[0].tolist());inter.append(float(clf.intercept_[0]));weights.append(w)
        if coef_dtype is None:coef_dtype=clf.coef_.dtype.name
        elif coef_dtype!=clf.coef_.dtype.name:raise RuntimeError('Mixed coefficient dtype')
    return dict(C=c,median=med.tolist(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=co,intercept=inter,positive_weight=weights,input_dtype=x.dtype.name,imputed_dtype=z.dtype.name,coef_dtype=coef_dtype)


def predict_block(x,b):
    # Preserve feature dtype and StandardScaler's two in-place rounding steps.
    # JSON coefficients retain their original numerical values and dtype.
    x=np.asarray(x,dtype=np.dtype(b['input_dtype']))
    if x.ndim!=2 or x.shape[1]!=len(b['median']) or np.isinf(x).any():raise ValueError('Invalid feature matrix')
    z=np.where(np.isfinite(x),x,np.asarray(b['median'],dtype=b['imputed_dtype'])).astype(b['imputed_dtype'],copy=True)
    z-=np.asarray(b['mean'],dtype=np.float64)
    z/=np.asarray(b['scale'],dtype=np.float64)
    z=np.clip(z,-10,10)/np.sqrt(x.shape[1])
    coef=np.asarray(b['coef'],dtype=b['coef_dtype']);inter=np.asarray(b['intercept'],dtype=b['coef_dtype'])
    # Match sklearn's per-label binary decision function, rather than a joint GEMM.
    return np.column_stack([expit(z@coef[j]+inter[j]) for j in range(3)])


def choose(ctx,x,splits):
    y=ctx['y'];n=len(y); cand=[]
    for c in CS:
        p=np.full((n,3),np.nan)
        for fit,iv in splits:p[iv]=predict_split(x,y,fit,iv,c)
        if not np.isfinite(p).all():raise RuntimeError('Incomplete grouped OOF')
        cand.append((scores(y,p,np)['mAP'],c,p))
    score,c,p=max(cand,key=lambda r:(r[0],-r[1]))
    return float(c),p,dict(inner_mAP=float(score),candidates=[dict(C=float(cc),mAP=float(a)) for a,cc,_ in cand])


def fuse(scores_by_block):
    return np.einsum('nkj,jk->nj', np.stack([scores_by_block[k] for k in KEYS], axis=1), W)


def fold_scores(ctx, x, fit, hold):
    y, groups = ctx['y'], ctx['groups']
    if set(groups[fit]) & set(groups[hold]):
        raise ValueError('Participant overlap')
    inner = list(GroupKFold(4).split(x['audio'][fit], y[fit], groups[fit]))
    parts = {k: component(ctx, x[k], fit, hold, inner) for k in KEYS}
    # Preserve the per-label arithmetic used in v61.
    def mix(index):
        a, b, c, d = (parts[k][index] for k in KEYS)
        local = .5*a + .5*c
        adv = .75*b + .25*d
        return np.column_stack([local[:, 0], adv[:, 1], local[:, 2]])
    return mix(0), mix(1), {k: parts[k][2] for k in KEYS}


def predict_locked(x, lock):
    if lock['labels'] != list(LABELS) or lock['feature_order'] != list(KEYS) or not np.array_equal(lock['fusion_weights'], W):
        raise ValueError('Unexpected model recipe')
    return fuse({k: predict_block(x[k], lock['blocks'][k]) for k in KEYS})
