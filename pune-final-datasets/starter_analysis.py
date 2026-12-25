"""Starter baseline: flat SALE log price-per-sqft, grouped-by-locality CV.
No sklearn needed (numpy ridge). Run from this folder: python starter_analysis.py
"""
import pandas as pd, numpy as np, os
here=os.path.dirname(os.path.abspath(__file__))
df=pd.read_csv(os.path.join(here,"10_flats_model_ready_ONLY.csv"))
sale=df[df.record_side=="SALE"].copy()
print(f"Flat SALE model-ready rows: {len(sale)}  localities: {sale.locality_name.nunique()}")
print(sale.groupby("pune_zone")["target_price_per_sqft"].agg(["count","median"]).round(0),"\n")

num_cols=["log_area_sqft","bhk_numeric","dist_operational_metro_km","dist_shivajinagar_cbd_km",
          "dist_pune_airport_km","water_tanker_risk_tier","asr_relevant_rate_inr_per_sqft",
          "maharera_lapsed_share","median_reported_delay_months"]
cat_cols=["pune_zone","target_area_basis","property_status","observation_type"]
def design(d,medians=None,levels=None):
    X=pd.DataFrame(index=d.index)
    medians=medians or {}
    for c in num_cols:
        med=medians.setdefault(c,d[c].median())
        X[c]=d[c].fillna(med)
    X["asr_relevant_rate_inr_per_sqft"]=np.log(X["asr_relevant_rate_inr_per_sqft"])
    levels=levels or {}
    for c in cat_cols:
        lv=levels.setdefault(c,sorted(d[c].fillna("UNKNOWN").unique()))
        for v in lv[1:]:
            X[f"{c}={v}"]=(d[c].fillna("UNKNOWN")==v).astype(float)
    return X.values,medians,levels

for name in ["median_baseline","ridge"]:
    errs=[]
    for fold in sorted(sale.cv_fold_grouped_by_locality.unique()):
        tr=sale[sale.cv_fold_grouped_by_locality!=fold]; te=sale[sale.cv_fold_grouped_by_locality==fold]
        if name=="median_baseline":
            pred=np.repeat(tr.target_price_per_sqft.median(),len(te))
        else:
            Xtr,med,lv=design(tr); Xte,_,_=design(te,med,lv)
            mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
            Xtr=np.c_[np.ones(len(Xtr)),(Xtr-mu)/sd]; Xte=np.c_[np.ones(len(Xte)),(Xte-mu)/sd]
            y=tr.log_target_price_per_sqft.values; lam=10.0
            beta=np.linalg.solve(Xtr.T@Xtr+lam*np.eye(Xtr.shape[1]),Xtr.T@y)
            pred=np.exp(Xte@beta)
        errs.append(np.abs(pred-te.target_price_per_sqft.values)/te.target_price_per_sqft.values)
    mape=np.concatenate(errs).mean()*100
    print(f"{name:16s} grouped-CV MAPE on flat sale Rs/sqft: {mape:.1f}%")
print("\nNote: grouped CV holds out whole localities, so this is harder (and more honest)")
print("than a random row split. Try adding locality target encoding inside each fold,")
print("or gradient boosting with the same folds, and compare.")
