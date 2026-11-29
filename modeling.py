import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier

import predict

numcols = predict.numcols
catcols = predict.catcols
thr = 0.2


def recallat(y, p, frac=0.15):
    y = np.asarray(y)
    p = np.asarray(p)
    n = int(frac * len(p))
    top = np.argsort(-p, kind="stable")[:n]
    return float(y[top].sum() / max(y.sum(), 1))


def costat(y, p, t=thr):
    y = np.asarray(y)
    pred = np.asarray(p) >= t
    fn = int(((y == 1) & (~pred)).sum())
    fp = int(((y == 0) & pred).sum())
    return float((4 * fn + fp) / len(y))


def evalprobs(y, p):
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "recall_at_15": round(recallat(y, p), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "cost": round(costat(y, p), 4),
    }


def makeprep(scale=True, dropcats=()):
    cats = [c for c in catcols if c not in dropcats]
    steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("sc", StandardScaler()))
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", Pipeline(steps), numcols), ("cat", cat, cats)])


def makehgb(**kw):
    prm = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31, "min_samples_leaf": 40,
           "l2_regularization": 1.0, "random_state": 42}
    prm.update(kw)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                         encoded_missing_value=np.nan)
    pre = ColumnTransformer([("cat", enc, catcols), ("num", "passthrough", numcols)])
    hgb = HistGradientBoostingClassifier(categorical_features=list(range(len(catcols))), **prm)
    return Pipeline([("pre", pre), ("hgb", hgb)])


def neighbours(xtr, xq, kmax, self_query=False):
    nn = NearestNeighbors(n_neighbors=kmax + 1 if self_query else kmax, algorithm="brute").fit(xtr)
    idx = nn.kneighbors(xq, return_distance=False)
    if self_query:
        isself = idx == np.arange(len(xq))[:, None]
        order = np.argsort(isself, axis=1, kind="stable")
        idx = np.take_along_axis(idx, order, axis=1)[:, :kmax]
    return idx


def knnprobs(xtr, ytr, xq, ks):
    ytr = np.asarray(ytr)
    idx = neighbours(xtr, xq, max(ks))
    cum = np.cumsum(ytr[idx], axis=1)
    return {k: cum[:, k - 1] / k for k in ks}


def bestfixedk(xtr, ytr, ks, frac=0.8):
    cut = int(len(xtr) * frac)
    pr = knnprobs(xtr[:cut], ytr[:cut], xtr[cut:], ks)
    costs = {k: costat(ytr[cut:], pr[k]) for k in ks}
    best = min(ks, key=lambda k: (costs[k], k))
    return best, costs


def fitlocalk(xtr, ytr, grid, m=20, r=3):
    ytr = np.asarray(ytr).astype(float)
    kmax = max(grid)
    idx = neighbours(xtr, xtr, kmax, self_query=True)
    cum = np.cumsum(ytr[idx], axis=1)
    soft = np.stack([cum[:, k - 1] / k for k in grid], axis=1)
    err = (soft - ytr[:, None]) ** 2
    local = err[idx[:, :m]].mean(axis=1)
    ki = np.array(grid)[np.argmin(local, axis=1)]
    sums = cum[np.arange(len(ytr)), ki - 1]
    cons = (2 * ytr + sums) / (2 + ki)
    nn = NearestNeighbors(n_neighbors=r, algorithm="brute").fit(xtr)
    return {"nn": nn, "cons": cons, "ki": ki, "r": r, "idx": idx}


def predictlocalk(model, xq):
    idx = model["nn"].kneighbors(xq, return_distance=False)
    return model["cons"][idx].mean(axis=1)
