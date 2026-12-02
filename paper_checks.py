"""Recompute paper evidence from saved predictions, preserving run and entity identity."""
from pathlib import Path
import csv,json
import numpy as np
from sklearn.metrics import average_precision_score
from collections import defaultdict
base=Path(__file__).resolve().parent
def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def counts(score,y,tau):
    take=score>=tau
    return int((take & y).sum()),int((take & ~y).sum())
def main():
    result={}
    for method in ("EDAPT-distance","MAGIC-style-matched"):
        for ds in ("cadets","theia","trace","streamspot","wget"):
            yfile=np.load(base/"training/data"/ds/"labels.npz")
            y=yfile["labels"].astype(bool);vals=[]
            for seed in range(5):
                run=base/"runs"/method/ds/f"seed{seed}"
                stored=json.loads((run/"METRICS.json").read_text(encoding="utf-8"))[0]
                with np.load(run/"TARGET_SCORES.npz") as d:
                    assert np.array_equal(yfile["ids"],d["ids"])
                    score=d["score"]
                with np.load(run/"REFERENCE_COMPONENTS.npz") as d:
                    tau=float(d["threshold"])
                tp,fp=counts(score,y,tau)
                ap=100*average_precision_score(y,score)
                f1=200*tp/(int(y.sum())+tp+fp)
                assert (tp,fp)==(stored["tp"],stored["fp"]) and np.allclose([ap,f1],[stored["grouped_ap"],stored["f1"]],atol=1e-7,rtol=0)
                vals.append([ap,f1])
            result[f"{ds}/{method}"]={"AP_F1_mean":np.mean(vals,axis=0).tolist(),"sample_sd":np.std(vals,axis=0,ddof=1).tolist()}
    y=np.load(base/"training/data/trace/labels.npz")["labels"].astype(bool)
    for r in rows(base/"controls/task1_decoupled_2x2_results.csv"):
        with np.load(base/"controls/crossed_scores"/f"seed{r['seed']}_{r['cell']}.npz") as d:
            tau=float(np.quantile(d['reference'].astype(np.float64),.99))
            tp,fp=counts(d['target'],y,tau)
            assert (tp,fp)==(int(r['tp']),int(r['fp']))
    q=defaultdict(list)
    for r in rows(base/"controls/fig7_topk_budget.csv"):
        k=int(r["K"])
        if k in (10,100,1000,10000):q[r["dataset"],k].append(100*int(r["hits_at_K"])/k)
    expected={"CADETS":[50,59,74.98,92.47],"THEIA":[33,61.30,95.81,99.46],"TRACE":[28,79.20,97.92,99.79]}
    for ds,v in expected.items():assert np.allclose([round(float(np.mean(q[ds,k])),2) for k in (10,100,1000,10000)],v)
    case=base/"figures/case/data"
    spec=json.loads((case/"selected_records.json").read_text())
    sid={r[0]:r[1] for r in spec["spec"]}
    with np.load(base/"runs/EDAPT-distance/cadets/seed0/TARGET_SCORES.npz") as d:
        order=np.lexsort((d['ids'],-d['score']));idx=d['ids'][order]
        for r in rows(case/'case_scores.csv'):
            at=np.where(idx==sid[r['entity']])[0].item()
            assert at+1==int(r['rank'].replace(',','')) and abs(float(d['score'][order[at]])-float(r['score']))<.0051
    with np.load(base/"training/data/cadets/test0.npz") as g:
        src,dst=g['edge_index']
        for a,b,_,_ in spec['edge_spec']:
            assert np.any((src==sid[a]) & (dst==sid[b]))
    out=base/'output';out.mkdir(exist_ok=True)
    (out/'paper_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print("Passed 50 baseline runs, TRACE crossed counts, 12 queue entries and CADETS case ranks and adjacency.")
if __name__=='__main__':main()


