import pandas as pd, numpy as np, os, glob
base="/home/hatch/workspace/your_files/pune-final-datasets"
files={"Flats":"10_flats_model_ready_ONLY.csv","Shops":"11_shops_model_ready_ONLY.csv","Houses":"12_houses_model_ready_ONLY.csv","Plots":"13_plots_model_ready_ONLY.csv"}
# columns derived from price/target: never features
leak=["price_inr","price_lakh","price_crore","price_per_sqft","log_price","log_price_per_sqft",
"target_price_per_sqft","log_target_price_per_sqft","market_to_asr_ratio","annual_rent_inr",
"rent_per_sqft_month","deposit_months_of_rent","maintenance_per_sqft_month","is_ppsf_outlier_review"]
num=["log_area_sqft","bhk_numeric","floor_ratio","building_age_mid_years","parking_count",
"dist_operational_metro_km","effective_metro_km_after_uc","metro_improvement_km_from_uc",
"nearest_it_hub_km","dist_shivajinagar_cbd_km","dist_pune_airport_km","dist_pune_railway_stn_km",
"dist_mumbai_pune_expwy_km","dist_nearest_highway_km","water_tanker_risk_tier","major_hospital_dist_km",
"maharera_lapsed_share","maharera_completed_share","maharera_risk_score_0_100","median_reported_delay_months"]
cat=["pune_zone","jurisdiction","target_area_basis","property_status","observation_type","furnishing_status","source_name"]
def design(d,extra_num=(),medians=None,levels=None):
    medians={} if medians is None else medians; levels={} if levels is None else levels
    X=pd.DataFrame(index=d.index)
    for c in num+list(extra_num):
        if c not in d: continue
        s=pd.to_numeric(d[c],errors="coerce")
        if c not in medians: medians[c]=s.median()
        v=s.fillna(medians[c])
        if c=="asr_relevant_rate_inr_per_sqft": v=np.log(v.clip(lower=1))
        X[c]=v
    for c in cat:
        if c not in d: continue
        s=d[c].fillna("UNKNOWN").astype(str)
        if c not in levels: levels[c]=sorted(s.unique())
        for v in levels[c][1:]: X[f"{c}={v}"]=(s==v).astype(float)
    return X.values,medians,levels
def cv(d,mode):
    errs=[]
    for fold in sorted(d.cv_fold_grouped_by_locality.unique()):
        tr=d[d.cv_fold_grouped_by_locality!=fold]; te=d[d.cv_fold_grouped_by_locality==fold]
        if mode=="median": pred=np.repeat(tr.target_price_per_sqft.median(),len(te))
        else:
            extra=["asr_relevant_rate_inr_per_sqft"] if mode in("safe_asr","leaky") else []
            if mode=="leaky": extra+=["market_to_asr_ratio"]
            Xtr,med,lv=design(tr,extra); Xte,_,_=design(te,extra,med,lv)
            mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
            Xtr=np.c_[np.ones(len(Xtr)),(Xtr-mu)/sd]; Xte=np.c_[np.ones(len(Xte)),(Xte-mu)/sd]
            lam=10.0; beta=np.linalg.solve(Xtr.T@Xtr+lam*np.eye(Xtr.shape[1]),Xtr.T@tr.log_target_price_per_sqft.values)
            pred=np.exp(Xte@beta)
        errs.append(np.abs(pred-te.target_price_per_sqft.values)/te.target_price_per_sqft.values)
    return np.concatenate(errs).mean()*100
rows=[]
for asset,f in files.items():
    d=pd.read_csv(os.path.join(base,f),low_memory=False)
    for side,g in d.groupby("record_side"):
        g=g.dropna(subset=["target_price_per_sqft","log_target_price_per_sqft","cv_fold_grouped_by_locality"]).copy()
        r={"asset":asset,"side":side,"n":len(g),"localities":g.locality_name.nunique(),
           "median_MAPE_%":round(cv(g,"median"),1),"ridge_no_ASR_MAPE_%":round(cv(g,"safe"),1),
           "ridge_with_ASR_MAPE_%":round(cv(g,"safe_asr"),1)}
        if side=="SALE": r["ridge_LEAKY_market_to_asr_MAPE_%"]=round(cv(g,"leaky"),1)
        rows.append(r); print(r)
pd.DataFrame(rows).to_csv("/home/hatch/workspace/proactivity/pune_safe_benchmark_2026-12-20.csv",index=False)
# dictionary role audit
dic=pd.read_csv(os.path.join(base,"15_data_dictionary.csv"))
bad=dic[dic.column.isin(leak) & ~dic.role.isin(["TARGET","TARGET_SOURCE"])]
print("\nTarget-derived columns not labelled TARGET/TARGET_SOURCE:")
print(bad.groupby(["column","role"]).size().to_string())
