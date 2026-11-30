"""
oracle.py - does adding each team's same-map strength improve on the control?

Called by logit_v4.py / valorant_v4.py with --oracle. Not a usable control: these
models deliberately use information from other rounds of the same map.
They are a diagnostic, NOT an upper bound on what pre-map skill features could add.

  control            the control's covariates, 5-fold CV grouped by match (the honest number)
  + team-on-map      plus one strength column per map (+1 when team A defends, -1 when team B
                     defends), learned from the OTHER rounds of the same map
                     (5-fold CV over rounds, so a round never predicts itself)
  + team-on-side     plus one column per map half: the defending team's strength on that side
                     in that half, again learned from the other rounds of the half
  in-sample          team-on-side fitted and scored on the same rounds (overfits; says nothing about a limit)

Reading the results: a small gain means little extra team strength can be ESTIMATED from a
map's own rounds with this penalized model. It does not show that skill features cannot help:
  - each strength comes from only about 14-18 rounds, so it is a noisy estimate
  - C = 0.03 was often chosen, the edge of the CS grid, so the penalty is not fully tuned
  - a legitimate model (tuned XGBoost, no same-map rounds) beat team-on-map on Valorant log loss
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

CS = [0.03, 0.1, 0.3, 1.0]


def _metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"accuracy": accuracy_score(y, p > 0.5), "AUC": roc_auc_score(y, p), "log loss": log_loss(y, p),
            "model-implied accuracy E[max(p,1-p)]": np.maximum(p, 1 - p).mean()}


def _cv(X, y, splits, C):
    p = np.zeros(len(y))
    for tr, te in splits:
        p[te] = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def _best_C(X, y, splits):
    """try a few penalty strengths, keep the best log loss (slightly optimistic: same rounds used to choose and score)"""
    best = None
    for C in CS:
        p = _cv(X, y, splits, C)
        ll = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, C, p)
    return best[1], best[2]


def team_on_map_oof(X_ctrl, y, map_id, def_team, C=0.03, seed=0):
    """out-of-fold predictions of control + team-on-map strength (5-fold CV over rounds)"""
    y = np.asarray(y).astype(int)
    Xc = sp.csr_matrix(StandardScaler().fit_transform(np.nan_to_num(np.asarray(X_ctrl, dtype=float))))
    map_id = pd.Series(np.asarray(map_id)).astype(str)
    def_team = pd.Series(np.asarray(def_team)).astype(str)
    sign = np.where(def_team == def_team.groupby(map_id).transform("first"), 1.0, -1.0)
    codes, uniq = pd.factorize(map_id)
    F = sp.csr_matrix((sign, (np.arange(len(y)), codes)), shape=(len(y), len(uniq)))
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Xc, y)
    return _cv(sp.hstack([Xc, F]).tocsr(), y, splits, C)


def run_oracle(X_ctrl, y, map_id, def_team, half, match_id, label):
    y = np.asarray(y).astype(int)
    Xc = sp.csr_matrix(StandardScaler().fit_transform(np.nan_to_num(np.asarray(X_ctrl, dtype=float))))
    map_id, def_team, half = map(lambda a: pd.Series(np.asarray(a)).astype(str), (map_id, def_team, half))

    # team-on-map: +1 if the map's first-listed team defends this round, -1 otherwise
    first_team = def_team.groupby(map_id).transform("first")
    sign = np.where(def_team == first_team, 1.0, -1.0)
    m_codes, m_uniq = pd.factorize(map_id)
    F_map = sp.csr_matrix((sign, (np.arange(len(y)), m_codes)), shape=(len(y), len(m_uniq)))
    # team-on-side: one intercept per map half (that half's defender is always the same team)
    h_codes, h_uniq = pd.factorize(map_id + "|" + half)
    F_half = sp.csr_matrix((np.ones(len(y)), (np.arange(len(y)), h_codes)), shape=(len(y), len(h_uniq)))

    grouped = list(GroupKFold(n_splits=5).split(Xc, y, groups=np.asarray(match_id)))
    by_round = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xc, y))

    rows = []
    p = _cv(Xc, y, grouped, 1.0)
    rows.append({"model": "control (match-grouped CV)", **_metrics(y, p)})
    p = _cv(Xc, y, by_round, 1.0)
    rows.append({"model": "control (round-level CV, for comparison)", **_metrics(y, p)})
    X1 = sp.hstack([Xc, F_map]).tocsr()
    C1, p = _best_C(X1, y, by_round)
    rows.append({"model": f"+ team-on-map strength (C={C1})", **_metrics(y, p)})
    X2 = sp.hstack([Xc, F_map, F_half]).tocsr()
    C2, p = _best_C(X2, y, by_round)
    rows.append({"model": f"+ team-on-side-per-half strength (C={C2})", **_metrics(y, p)})
    p = LogisticRegression(C=10.0, max_iter=3000).fit(X2, y).predict_proba(X2)[:, 1]
    rows.append({"model": "in-sample, team-on-side (C=10, overfit)", **_metrics(y, p)})

    t = pd.DataFrame(rows).set_index("model")
    print(f"\nSAME-MAP STRENGTH TEST (oracle) - {label}: {len(y):,} rounds, {len(m_uniq):,} maps")
    print("Rows 3-5 use rounds of the same map: a diagnostic, not usable controls and not upper bounds.\n")
    out = t.copy()
    out["accuracy"] = (out["accuracy"] * 100).map("{:.2f}%".format)
    out["model-implied accuracy E[max(p,1-p)]"] = (out["model-implied accuracy E[max(p,1-p)]"] * 100).map("{:.2f}%".format)
    print(out.to_string(float_format="%.4f"))
    return t
