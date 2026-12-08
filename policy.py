
"""CairoGo V4 decision policy."""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))

ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}


def capacity(n):
    return int(math.floor(RULES["capacity_share"] * n + 1e-9))


def budget(n):
    return RULES["budget_per_request"] * n


def eligible(req, action):
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce")
        return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss for every request."""
    trips = history.reindex(req["customer_id"])
    trips = pd.to_numeric(trips, errors="coerce").fillna(0)
    trips = trips.clip(upper=RULES["loss"]["trip_cap"]).astype(int).to_numpy()

    loss = (
        RULES["loss"]["base_loss"]
        + RULES["loss"]["per_completed_trip"] * trips
    )

    return trips, loss


def eib(p, loss, action):
    """Estimated incremental benefit of an action."""
    return (
        np.asarray(p) * EFF[action] * np.asarray(loss)
        - COST[action]
    )


def no_action(req, p, loss):
    return np.array(["NO_ACTION"] * len(req), dtype=object)


def top_risk_contact(req, p, loss):
    actions = no_action(req, p, loss)
    k = capacity(len(req))
    idx = order(p, req.trip_id)[:k]
    actions[idx] = "CONTACT_CUSTOMER"
    return actions


def best_action(req, p, loss, lam=0.0):
    actions = no_action(req, p, loss)
    best = np.zeros(len(req))

    for a in ACTIONS:
        if a == "NO_ACTION":
            continue

        benefit = eib(p, loss, a)
        score = benefit - lam * COST[a]

        take = eligible(req, a) & (benefit > 0) & (score > best)

        actions[take] = a
        best[take] = score[take]

    return actions


def cost_aware(req, p, loss):
    chosen = best_action(req, p, loss)

    scores = np.zeros(len(req))

    for a in ACTIONS:
        if a == "NO_ACTION":
            continue

        mask = chosen == a
        scores[mask] = eib(p[mask], loss[mask], a)

    idx = order(scores, req.trip_id)

    actions = no_action(req, p, loss)
    spent = 0
    count = 0

    for i in idx:
        a = chosen[i]

        if a == "NO_ACTION":
            continue

        if count >= capacity(len(req)):
            break

        if spent + COST[a] <= budget(len(req)):
            actions[i] = a
            spent += COST[a]
            count += 1

    return actions


def proposed(req, p, loss):
    lam = 0.25
    chosen = best_action(req, p, loss, lam)

    scores = np.zeros(len(req))

    for a in ACTIONS:
        if a == "NO_ACTION":
            continue

        mask = chosen == a
        scores[mask] = eib(p[mask], loss[mask], a) - lam * COST[a]

    idx = order(scores, req.trip_id)

    actions = no_action(req, p, loss)
    spent = 0
    count = 0

    for i in idx:
        a = chosen[i]

        if a == "NO_ACTION":
            continue

        if count >= capacity(len(req)):
            break

        if spent + COST[a] <= budget(len(req)):
            actions[i] = a
            spent += COST[a]
            count += 1

    return actions


POLICIES = {
    "no_action": no_action,
    "top_risk_contact": top_risk_contact,
    "cost_aware": cost_aware,
    "proposed": proposed
}


def check(req, actions):
    a = pd.Series(actions, dtype=object)
    bad = []

    if not a.isin(ACTIONS).all():
        bad.append("unknown action")

    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any():
            bad.append(f"{x} used on an ineligible request")

    if (a != "NO_ACTION").sum() > capacity(len(req)):
        bad.append("over capacity")

    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9:
        bad.append("over budget")

    if bad:
        raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--policy", default="proposed", choices=list(POLICIES))
    ap.add_argument("--summary")

    x = ap.parse_args()

    req = pd.read_csv(x.input).reset_index(drop=True)
    pr = pd.read_csv(x.predictions)

    p = req[["trip_id"]].merge(
        pr, on="trip_id", how="left"
    ).p_fail.to_numpy(float)

    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all():
        raise SystemExit(
            "predictions must give a p_fail in [0,1] for every request"
        )

    hist = pd.read_csv(
        os.path.join(HERE, "customer_history.csv")
    ).set_index("customer_id").completed_trips

    trips, loss = est_loss(req, hist)

    actions = POLICIES[x.policy](req, p, loss)
    check(req, actions)

    ben = np.array([
        0.0 if a == "NO_ACTION"
        else float(eib([p[i]], [loss[i]], a)[0])
        for i, a in enumerate(actions)
    ])

    out = pd.DataFrame({
        "trip_id": req.trip_id,
        "action": actions,
        "p_fail": p,
        "completed_trips": trips.astype(int),
        "est_loss": loss,
        "est_benefit": ben.round(6)
    })

    out.to_csv(x.output, index=False)

    if x.summary:
        s = {
            "n_requests": int(len(out)),
            "capacity": capacity(len(out)),
            "budget": budget(len(out)),
            "n_actions": int((out.action != "NO_ACTION").sum()),
            "actions_by_type": {
                a: int((out.action == a).sum()) for a in ACTIONS
            },
            "total_cost": float(sum(COST[a] for a in out.action)),
            "est_benefit_total": round(float(out.est_benefit.sum()), 2),
            "note": "estimated benefit under published assumptions - simulated, not observed profit"
        }

        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
