import pandas as pd
leakcols=["actual_trip_time_min","cancel_reason","driver_arrival_min","trip_rating"]
reqcols = ["trip_id","customer_id", "driver_id","request_ts","pickup_zone","dropoff_zone","distance_km","surge_multiplier","est_fare","eta_estimate_min","weather","payment_method","service_level"]
zonemap = {"Heliopolis" : "Heliopolis District", "Mohandessin":"Mohandessin District"}
#fixes old zone names in pickup and dropoff
def fixzones(df,zonesdf=None):
    out =  df.copy()
    m=dict(zonemap)
    if zonesdf is not None:
        for i,r in zonesdf.iterrows():
            if pd.notna(r["legacy_name"]) and pd.notna(r["zone_name"]):
                m[r["legacy_name"]]= r["zone_name"]
    if "pickup_zone" in out.columns:
        out["pickup_zone"]=out["pickup_zone"].replace(m)
    if "dropoff_zone" in out.columns:
        out["dropoff_zone"]  = out["dropoff_zone"].replace(m)
    return out


#divides est_fare by 100 when its in piasters

def fixfare(df):
    out=df.copy()
    if "est_fare" not in out.columns:
        return out
    mask =  out["est_fare"]>1000
    if "request_ts" in out.columns:
        ts= pd.to_datetime(out["request_ts"],errors="coerce")
        mask= mask | (ts>="2026-08-26")

    out.loc[mask,"est_fare"] = out.loc[mask,"est_fare"]/100.0
    return out
#runs zone and fare fixes and drops post request cols
def cleandata(df,dropleak=True,zonesdf=None):
    out = fixzones(df,zonesdf=zonesdf)
    out=fixfare(out)
    if dropleak:
        cols= [c for c in leakcols if c in out.columns]
        if cols:
            out= out.drop(columns=cols)
    return out


#sorts by time then splits train and val
def timesplit(df,frac=0.8):
    s= df.sort_values("request_ts").reset_index(drop=True)
    cut =  int(len(s)*frac)
    return s.iloc[:cut].copy(),s.iloc[cut:].copy()
