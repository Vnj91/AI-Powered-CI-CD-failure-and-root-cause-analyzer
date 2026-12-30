"""One-shot offline comparison. All output stays beside this script."""
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

start = time.monotonic()
signal.alarm(175)
out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root))
from src.prediction import FailureFeatureExtractor as E, validate_dataset  # noqa: E402

def save(name, obj):
    with (out/name).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=str)

old = out.parent/"rf-viva-uBHGiD01"
prev = json.loads((old/"selection.json").read_text())
src = root/"data/historical_runs.csv"
assert hashlib.sha256(src.read_bytes()).hexdigest() == prev["data_sha256"]
original = joblib.load(root/"models/failure_predictor.joblib")
tuned = joblib.load(old/"candidate/failure_predictor.joblib")
d = pd.read_csv(src)
d.timestamp = pd.to_datetime(d.timestamp, utc=True)
d = d.sort_values(["timestamp","run_id"]).reset_index(drop=True)
k = prev["split"]
assert k == original["split_index"] == tuned["split_index"] == 39
assert d.timestamp.iloc[k] == pd.Timestamp(original["metrics"]["time_split_at"])
assert d.run_id.is_unique and d.timestamp.is_unique and d.repository.nunique()==1
assert validate_dataset(d.iloc[:k]).sufficient_for_training
g = json.loads((root/"data/generated_runs.json").read_text())["runs"]
completed = {r["run_id"]: r for r in g if r["completed_at"] and r["actual_conclusion"]}
history = [c for c in E.feature_columns() if c.startswith(("previous_", "recent_", "similar_"))]

def features(frame):
    raw,y = E.prepare_training_frame(frame)
    assert y.equals(frame.actual_failure)
    safe = raw.copy()
    known, all_rows, audit = {}, {}, []
    for i,r in frame.iterrows():
        def failures(rows, field):
            return {j for j,a in rows.items() if a.actual_failure and a[field]==r[field]}
        W, B = (failures(all_rows,f) for f in ("workflow_name","branch"))
        assert r.similar_previous_failures == len(W)+len(B)
        assert r.previous_failure_count == r.recent_failure_count == int(y.iloc[max(0,i-10):i].sum())
        prior = {j:a for j,(t,a) in sorted(known.items(), key=lambda p:p[1][0]) if t<r.timestamp}
        w,b = (failures(prior,f) for f in ("workflow_name","branch"))
        recent = list(prior)[-10:]
        count = sum(int(prior[j].actual_failure) for j in recent)
        branch = [a.actual_failure for a in prior.values() if a.branch==r.branch]
        status = ("failure" if branch[-1] else "success") if branch else "unknown"
        fields = dict(previous_run_status=status, recent_failure_count=count,
                      previous_failure_count=count, recent_failure_rate=count/max(1,len(recent)),
                      previous_failures_same_workflow=len(w),previous_failures_same_branch=len(b),
                      similar_previous_failures=len(w|b))
        row = E.to_feature_row(fields)
        safe.loc[i,history] = [row[c] for c in history]
        audit.append(dict(run_id=int(r.run_id), overlapping_ids=sorted(W&B),
                          stored=int(r.similar_previous_failures), distinct_start_order=len(W|B),
                          prior_completed_ids=list(prior), verified_history=fields))
        all_rows[int(r.run_id)] = r
        rec = completed.get(r.run_id)
        if rec:
            assert rec["actual_conclusion"]==r.conclusion and rec["commit_sha"]==r.commit_sha
            t = pd.Timestamp(rec["completed_at"])
            assert t >= r.timestamp
            known[int(r.run_id)] = (t,r)
    return dict(raw=raw, verified=safe, static=raw.drop(columns=history)),y,audit

def select(x):
    keep, drop = [], {}
    for c in x:
        if x[c].nunique(dropna=False)<=1:
            drop[c]="constant"
            continue
        alias = next((a for a in keep if np.array_equal(x[c],x[a])),None)
        if alias:
            drop[c]="identical to "+alias
        else:
            keep.append(c)
    return keep,drop

def score(y,p,t):
    a = np.asarray(y)==1
    pred = np.asarray(p)>=t
    tn,fp,fn,tp = np.bincount(2*a.astype(int)+pred,minlength=4).tolist()
    return dict(accuracy=(tn+tp)/len(a),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),matrix=[[tn,fp],[fn,tp]])

lr = Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),
               ("model",LogisticRegression(random_state=42,max_iter=2000))])
rf = original["pipeline"]
spec = {"original":("raw",rf),"optimized":("raw",tuned["pipeline"]),
        "corrected_RF":("verified",rf),"corrected_LR":("verified",lr),
        "static_RF":("static",rf),"static_LR":("static",lr),
        "majority":("static",DummyClassifier(strategy="most_frequent"))}
eligible = ["corrected_RF","corrected_LR","static_RF","static_LR","majority"]

def fit_score(name,frames,y,a,b,final=False):
    kind,pipe = spec[name]
    x = frames[kind]
    keep,drop = (list(x),{}) if kind=="raw" else select(x.iloc[a])
    if final and kind=="raw":
        model = pipe
    else:
        model = clone(pipe)
        if isinstance(model,Pipeline) and hasattr(model[-1],"n_estimators"):
            model.set_params(model__n_jobs=1)
        model.fit(x.iloc[a][keep],y.iloc[a])
    p = model.predict_proba(x.iloc[b][keep])[:,1]
    return dict(columns=keep,dropped=drop,prob=p.tolist(),actual=y.iloc[b].tolist(),
                run_ids=d.run_id.iloc[b].tolist(),n_train=len(a)),model

X,Y,_ = features(d.iloc[:k])
folds,skipped = {n:[] for n in spec},[]
for a,b in TimeSeriesSplit(n_splits=5).split(X["raw"]):
    assert a.max()<b.min() and b.max()<k
    if min(Y.iloc[a].nunique(),Y.iloc[b].nunique())<2:
        skipped.append(b.tolist())
        continue
    for name in spec:
        folds[name].append(fit_score(name,X,Y,a,b)[0])

def evaluate(rows,t):
    scores=[score(r["actual"],r["prob"],t) for r in rows]
    means={m:float(np.mean([s[m] for s in scores])) for m in ("accuracy","precision","recall","f1")}
    return dict(threshold=t,**means,matrix=np.sum([s["matrix"] for s in scores],axis=0).tolist(),folds=scores)

def rank(s):
    return s["f1"],s["accuracy"],s["recall"],-abs(s["threshold"]-.5)

grid = {n:[evaluate(rows,i/100) for i in range(30,81)] for n,rows in folds.items()}
best = {n:max(grid[n],key=rank) for n in spec}
winner = max(eligible,key=lambda n:rank(best[n]))
save("validation.json",dict(data_sha256=prev["data_sha256"],split=k,skipped=skipped,folds=folds,grid=grid))
save("locked.json",dict(winner=winner,eligible=eligible,best=best,
     criterion="Mean fold F1, accuracy, recall, closest to 0.50, first in iteration order"))
print("locked",winner,flush=True)
X,Y,audit = features(d)
save("history.json",audit)
test={}
for n in spec:
    row,model=fit_score(n,X,Y,np.arange(k),np.arange(k,len(d)),True)
    t=best[n]["threshold"]
    row.update(threshold=t,metrics=score(row["actual"],row["prob"],t))
    if n in ("original","optimized"):
        row["fixed_050"]=score(row["actual"],row["prob"],.5)
    if n in eligible:
        joblib.dump(dict(pipeline=model,feature_columns=row["columns"],threshold=t,
                     input_type=spec[n][0],split_index=k,experimental=True),out/(n+".joblib"))
    test[n]=row
    print(n,{m:round(best[n][m],4) for m in ["threshold","accuracy","precision","recall","f1"]},
          best[n]["matrix"],row["metrics"],len(row["columns"]))
save("exploratory.json",dict(results=test,seconds=time.monotonic()-start))
print("winner probabilities",test[winner]["prob"])
