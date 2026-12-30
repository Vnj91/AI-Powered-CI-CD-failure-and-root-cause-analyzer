"""Offline binary-risk comparison. Run once in this folder, with backup/ present."""
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
import hashlib
import json
import signal
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from src.prediction import FailureFeatureExtractor as Features, FailurePredictor, validate_dataset  # noqa: E402
from src.prediction.evaluator import evaluate_classifier  # noqa: E402

GRID = dict(n_estimators=[100, 300], max_depth=[3, 5, 8], min_samples_split=[2, 4],
            min_samples_leaf=[1, 2, 3], class_weight=["balanced", None], random_state=[42])
METRICS = ("accuracy", "precision", "recall", "f1")


def write(name, obj):
    with (OUT / name).open("x") as handle:
        json.dump(obj, handle, default=str, indent=2, allow_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y, prob, n, stamp=None):
    return evaluate_classifier(y, (prob >= 0.5).astype(int), prob, n, len(y), stamp).model_dump()


def majority(y, size):
    return np.full(size, int(y.mean() > .5), dtype=float)


def configure(pipe, params):
    return clone(pipe).set_params(**{"model__"+key: value for key, value in params.items()})


def cross_validate(pipe, params, X, y, folds):
    result = []
    for train, valid in folds:
        if pipe is None:
            prob = majority(y.iloc[train], len(valid))
        else:
            model = configure(pipe, params).set_params(model__n_jobs=1)
            model.fit(X.iloc[train], y.iloc[train])
            prob = model.predict_proba(X.iloc[valid])[:, 1]
        result.append(scores(y.iloc[valid], prob, len(train)))
    return dict(params=params, folds=result,
                mean={m: float(np.mean([row[m] for row in result])) for m in METRICS})


def main():
    start = monotonic()
    signal.alarm(295)
    if (OUT / "selection.json").exists():
        raise RuntimeError("Selection already locked. Do not repeat holdout evaluation.")
    path = ROOT / "data/historical_runs.csv"
    sha = digest(path)
    original = joblib.load(OUT / "backup/failure_predictor.joblib")
    pipeline = original["pipeline"]
    assert original["feature_columns"] == Features.feature_columns()
    assert original["target_column"] == "actual_failure"
    data = pd.read_csv(path)
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True)
    data = data.sort_values(["timestamp", "run_id"]).reset_index(drop=True)
    k = original["split_index"]
    assert k == int(.8 * len(data)) == original["metrics"]["train_rows"]
    assert len(data)-k == original["metrics"]["test_rows"]
    assert data.timestamp.iloc[k] == pd.Timestamp(original["metrics"]["time_split_at"])
    assert data.timestamp.is_unique and data.run_id.is_unique and data.repository.nunique() == 1
    train = data.iloc[:k].copy()
    check = validate_dataset(train)
    assert check.sufficient_for_training and not check.leakage_columns_in_features
    X, y = Features.prepare_training_frame(train)
    assert y.equals(train.actual_failure)
    folds, log = [], []
    for a, b in TimeSeriesSplit(n_splits=5).split(train):
        assert a.max() < b.min() and b.max() < k
        valid = y.iloc[a].nunique() == y.iloc[b].nunique() == 2
        log.append(dict(train_size=len(a), validation_indices=b.tolist(), used=valid,
                        reason=None if valid else "single-class training or validation"))
        if valid:
            folds.append((a,b))
    if not folds:
        raise ValueError("No valid chronological splits")
    base_cv = cross_validate(None, {}, X, y, folds)
    original_cv = cross_validate(pipeline, {}, X, y, folds)
    grid = list(ParameterGrid(GRID))
    print("Training rows", k, "folds", log, "candidates", len(grid), flush=True)
    with joblib.parallel_config(backend="loky", n_jobs=5, inner_max_num_threads=1):
        results = joblib.Parallel(verbose=5)(
            joblib.delayed(cross_validate)(pipeline, p, X, y, folds) for p in grid)
    assert len(results) == 72
    order = ("f1", "accuracy", "recall")
    results.sort(key=lambda row: tuple(row["mean"][m] for m in order), reverse=True)
    winner = results[0]
    write("selection.json", dict(data_sha256=sha, sklearn=sklearn.__version__, split=k,
          original_params=pipeline.named_steps["model"].get_params(), folds=log,
          ranking=list(order), tie_rule="stable ParameterGrid order", threshold=.5,
          majority=base_cv, original=original_cv, selected=winner, candidates=results))
    print("Locked", winner["params"], winner["mean"], flush=True)
    fitted = configure(pipeline, winner["params"]).fit(X,y)
    # Confirm that the backed-up original is a fit to exactly the same prefix.
    refit = clone(pipeline).fit(X,y)
    identical = all(np.array_equal(a.tree_.value,b.tree_.value)
                    and np.array_equal(a.tree_.threshold,b.tree_.threshold)
                    and np.array_equal(a.tree_.feature,b.tree_.feature)
                    for a,b in zip(refit[-1].estimators_,pipeline[-1].estimators_,strict=True))
    assert digest(path) == sha
    test = data.iloc[k:].reset_index(drop=True)
    Xt, yt = Features.prepare_training_frame(test)
    assert yt.equals(test.actual_failure) and validate_dataset(data).sufficient_for_training
    assert data.conclusion.map({"failure":1,"success":0,"timed_out":1,"action_required":1,
                                "startup_failure":1}).eq(data.actual_failure).all()
    # Exactly one vector of holdout probabilities per model. No refit after scoring.
    probs = {"majority":majority(y,len(test)),
             "original":(pipeline if identical else refit).predict_proba(Xt)[:,1],
             "candidate":fitted.predict_proba(Xt)[:,1]}
    stamp = test.timestamp.iloc[0].to_pydatetime()
    metrics = {name:scores(yt,prob,k,stamp) for name,prob in probs.items()}
    write("holdout.json",dict(metrics=metrics, original_fit_matches_backup=identical,
          run_ids=test.run_id.tolist(), actual=yt.tolist(),
          failure_probabilities={n:v.tolist() for n,v in probs.items()},
          seconds=monotonic()-start, data_sha256=sha))
    dest = OUT/"candidate"
    dest.mkdir()
    artifact = dict(original, pipeline=fitted, trained_at=datetime.now(UTC).isoformat(),
                    metrics=metrics["candidate"], random_state=42)
    joblib.dump(artifact, dest/"failure_predictor.joblib")
    write("candidate/failure_predictor_metadata.json", artifact["metrics"])
    loaded = FailurePredictor(dest/"failure_predictor.joblib", dest/"failure_predictor_metadata.json")
    assert loaded.available and loaded.feature_columns == list(X.columns)
    assert loaded.predict(X.iloc[[0]]).model_available
    print("Original fit matches backup", identical, "holdout", metrics, "elapsed", monotonic()-start)


if __name__ == "__main__":
    main()
