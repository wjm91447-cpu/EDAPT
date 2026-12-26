"""Algorithm 1 for frozen scorer outputs. Run with revision/ on sys.path."""
import numpy as np
from sklearn.metrics import average_precision_score
from diagnostic_ablation import grouped_contributions
from quantile_deletion import deletion_sensitivity_exact

def evaluate(ids, y, scores, cutoff, *, strict=False, subset_ids=None):
    ids,s=np.asarray(ids),np.asarray(scores, dtype=np.float64)
    if ids.ndim!=1 or not len(ids) or s.shape!=ids.shape or len(np.unique(ids))!=len(ids):
        raise ValueError('Require nonempty aligned scores and unique IDs')
    if not np.isfinite(s).all() or not np.isfinite(cutoff):
        raise ValueError('Require finite scores and threshold')
    if y is None:
        if subset_ids is not None:
            raise ValueError('AP decomposition requires labels')
        return dict(ids=ids,y=None,scores=s,cutoff=cutoff,strict=strict,
                    alerts=(s>cutoff if strict else s>=cutoff))
    y=np.asarray(y)
    if ids.ndim!=1 or not len(ids) or y.shape!=ids.shape or s.shape!=ids.shape:
        raise ValueError('Expected corresponding nonempty ID, label and score vectors')
    if len(np.unique(ids))!=len(ids) or not np.isin(y,[0,1]).all() or not np.isfinite(s).all() or not np.isfinite(cutoff):
        raise ValueError('Require unique IDs, binary labels and finite scores and cutoff')
    a=s>cutoff if strict else s>=cutoff
    pos=y.astype(bool)
    tn,fp,fn,tp=np.bincount(2*pos.astype(int)+a,minlength=4).tolist()
    result=dict(ids=ids,y=pos,strict=strict,scores=s,cutoff=cutoff,alerts=a,tp=tp,fp=fp,tn=tn,fn=fn,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                ap=average_precision_score(pos,s) if pos.any() else None)
    if subset_ids is not None:
        subset=np.isin(ids,subset_ids)
        if subset.sum()!=len(set(subset_ids)):
            raise ValueError('Unknown subset ID')
        result['allocation'], result['standalone_ap'] = grouped_contributions(
            s, pos, subset, return_standalone=True)
    return result

def paired(base,alt,mode):
    """Join by ID, allowing arbitrary row order. Verify upstream controls in the caller."""
    if mode not in ('scoring','calibration'):
        raise ValueError('Use transfer() for different targets')
    left,right=[np.argsort(r['ids']) for r in (base,alt)]
    ids=base['ids'][left]
    if not np.array_equal(ids,alt['ids'][right]):
        raise ValueError('Target IDs differ')
    if (base['y'] is None) != (alt['y'] is None):
        raise ValueError('Labels supplied in only one condition')
    y=None if base['y'] is None else base['y'][left]
    if y is not None and not np.array_equal(y,alt['y'][right]):
        raise ValueError('Target labels differ')
    if mode=='calibration' and not np.array_equal(base['scores'][left],alt['scores'][right]):
        raise ValueError('Calibration comparison requires identical target scores')
    a,b=base['alerts'][left],alt['alerts'][right]
    result={'entered':ids[~a & b], 'exited':ids[a & ~b]}
    if mode=='calibration' and alt['cutoff']>base['cutoff'] and base['strict']==alt['strict']:
        lost=base['scores'][left][a & ~b]
        counts=np.unique(lost,return_counts=True)[1]
        result['m_tie']=float(counts.max()/len(ids)) if len(counts) else 0.
    if y is None:
        return result
    for c in (0,1):
        inside,outside=ids[(y==c)&~a&b],ids[(y==c)&a&~b]
        u,v=len(inside),len(outside)
        result[c]=dict(entered=inside,exited=outside,delta=u-v,changed=u+v,hidden=2*min(u,v))
        c0,c1=int((a & (y==c)).sum()),int((b & (y==c)).sum())
        result[c]['turnover_bounds']=(abs(c0-c1),min(c0+c1,2*int((y==c).sum())-c0-c1))
    return result

def calibrated(ids,y,scores,reference,q,subset_ids=None):
    """Inclusive upper-tail linear quantile rule, frozen scorer."""
    _, counts, cutoff, _, _ = deletion_sensitivity_exact(reference, scores, q)
    out=evaluate(ids,y,scores,cutoff,subset_ids=subset_ids)
    out['counts']=counts
    out['sensitive']=out['ids'][out['counts']>0]
    return out

def transfer(windows,cutoff):
    """Each mapping value is (ids,labels,scores) from the same frozen scorer."""
    return {key:evaluate(*records,cutoff) for key,records in windows.items()}
