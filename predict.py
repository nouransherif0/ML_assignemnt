import argparse
import os
import numpy as np
import pandas as pd
import joblib

# same repairs as cleaning.py, copied here so predict.py runs alone on raw requests
zonemap = {"Heliopolis": "Heliopolis District", "Mohandessin": "Mohandessin District"}
shiftday = "2026-08-26"
leakcols = ["actual_trip_time_min", "cancel_reason", "driver_arrival_min", "trip_rating"]

reqcols = ["trip_id", "customer_id", "driver_id", "request_ts", "pickup_zone", "dropoff_zone", "distance_km",
           "surge_multiplier", "est_fare", "eta_estimate_min", "weather", "payment_method", "service_level"]

numcols = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "fare_per_km", "hour", "dow", "rush", "post_period",
           "pickup_metro", "dropoff_metro", "same_zone", "driver_exp", "driver_rating", "rating_missing",
           "driver_tenure", "cust_tenure", "driver_home_pickup", "cust_home_pickup"]
catcols = ["weather", "payment_method", "service_level", "pickup_zone", "pickup_type", "dropoff_type",
           "loyalty_tier", "channel", "vehicle_type"]

modelpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "cairogo_bundle.joblib")


def fixrequests(df, zmap=None, fixunit=True):
    out = df.copy()
    m = dict(zonemap)
    if zmap:
        m.update(zmap)
    for c in ["pickup_zone", "dropoff_zone"]:
        if c in out.columns:
            out[c] = out[c].replace(m)
    if fixunit and "est_fare" in out.columns:
        out["est_fare"] = pd.to_numeric(out["est_fare"], errors="coerce")
        # old fares are below 700 and new-app fares above 2800, so the value alone tells the unit;
        # this also keeps the repair safe to apply twice
        mask = out["est_fare"] > 1000
        out.loc[mask, "est_fare"] = out.loc[mask, "est_fare"] / 100.0
    return out


def makelookups(zonesdf, driversdf, customersdf):
    zmap = {}
    for _, r in zonesdf.iterrows():
        if pd.notna(r["legacy_name"]) and pd.notna(r["zone_name"]):
            zmap[r["legacy_name"]] = r["zone_name"]
    zones = zonesdf.set_index("zone_name")[["zone_type", "has_metro"]].to_dict("index")
    drivers = driversdf.set_index("driver_id")[["vehicle_type", "experience_months", "home_zone", "rating_avg", "join_date"]].to_dict("index")
    custs = customersdf.set_index("customer_id")[["signup_date", "channel", "home_zone", "loyalty_tier"]].to_dict("index")
    return {"zmap": zmap, "zones": zones, "drivers": drivers, "custs": custs}


def buildfeatures(df, lk, fixunit=True):
    d = fixrequests(df, lk["zmap"], fixunit=fixunit)
    for c in reqcols:
        if c not in d.columns:
            d[c] = np.nan
    d = d.reset_index(drop=True)

    zt = pd.DataFrame.from_dict(lk["zones"], orient="index")
    dr = pd.DataFrame.from_dict(lk["drivers"], orient="index")
    cu = pd.DataFrame.from_dict(lk["custs"], orient="index")

    ts = pd.to_datetime(d["request_ts"], errors="coerce")
    dist = pd.to_numeric(d["distance_km"], errors="coerce")
    fare = pd.to_numeric(d["est_fare"], errors="coerce")

    x = pd.DataFrame(index=d.index)
    x["distance_km"] = dist
    x["surge_multiplier"] = pd.to_numeric(d["surge_multiplier"], errors="coerce")
    x["est_fare"] = fare
    x["eta_estimate_min"] = pd.to_numeric(d["eta_estimate_min"], errors="coerce")
    x["fare_per_km"] = fare / dist.where(dist > 0.1, 0.1)
    x["hour"] = ts.dt.hour.astype(float)
    x["dow"] = ts.dt.dayofweek.astype(float)
    # 1 from the day the new app version and the driver incentive programme started (unknown time counts as new)
    x["post_period"] = ((ts >= shiftday) | ts.isna()).astype(float)
    x["rush"] = x["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(float).where(ts.notna())

    pz = d["pickup_zone"].astype(object)
    dz = d["dropoff_zone"].astype(object)
    x["pickup_type"] = pz.map(zt["zone_type"]) if len(zt) else np.nan
    x["dropoff_type"] = dz.map(zt["zone_type"]) if len(zt) else np.nan
    x["pickup_metro"] = pd.to_numeric(pz.map(zt["has_metro"]), errors="coerce")
    x["dropoff_metro"] = pd.to_numeric(dz.map(zt["has_metro"]), errors="coerce")
    x["same_zone"] = (pz == dz).astype(float).where(pz.notna() & dz.notna())

    did = pd.to_numeric(d["driver_id"], errors="coerce")
    cid = pd.to_numeric(d["customer_id"], errors="coerce")
    dd = dr.reindex(did.values)
    cc = cu.reindex(cid.values)
    dd.index = d.index
    cc.index = d.index
    known = did.isin(dr.index)
    x["driver_exp"] = pd.to_numeric(dd["experience_months"], errors="coerce")
    x["driver_rating"] = pd.to_numeric(dd["rating_avg"], errors="coerce")
    x["rating_missing"] = x["driver_rating"].isna().astype(float)
    x["driver_tenure"] = (ts - pd.to_datetime(dd["join_date"], errors="coerce")).dt.days.astype(float)
    x["cust_tenure"] = (ts - pd.to_datetime(cc["signup_date"], errors="coerce")).dt.days.astype(float)
    x["driver_home_pickup"] = (dd["home_zone"] == pz).astype(float).where(known & pz.notna())
    x["cust_home_pickup"] = (cc["home_zone"] == pz).astype(float).where(cc["home_zone"].notna() & pz.notna())

    x["weather"] = d["weather"].astype(object)
    x["payment_method"] = d["payment_method"].astype(object)
    x["service_level"] = d["service_level"].astype(object)
    x["pickup_zone"] = pz
    x["loyalty_tier"] = cc["loyalty_tier"].astype(object)
    x["channel"] = cc["channel"].astype(object)
    x["vehicle_type"] = dd["vehicle_type"].astype(object)

    x = x[numcols + catcols]
    x[numcols] = x[numcols].replace([np.inf, -np.inf], np.nan).astype(float)
    return x


def loadbundle(path=modelpath):
    return joblib.load(path)


def scoredf(df, bundle=None):
    if bundle is None:
        bundle = loadbundle()
    x = buildfeatures(df, bundle["lookups"])
    p = bundle["model"].predict_proba(x)[:, 1]
    p = np.nan_to_num(p, nan=float(bundle.get("base_rate", 0.2)))
    return np.clip(p, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    p = scoredf(df)
    ids = df["trip_id"] if "trip_id" in df.columns else pd.Series(range(len(df)))
    pd.DataFrame({"trip_id": ids.values, "p_fail": p}).to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
