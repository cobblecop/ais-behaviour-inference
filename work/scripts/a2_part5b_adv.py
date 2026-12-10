"""A2 part 5b: per-ship aggregation + adversarial validation (features only, NO labels)."""
import duckdb, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
WS = str(ROOT)
con=duckdb.connect(); con.execute("PRAGMA threads=6")
out=[]
def p(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)

p("## 5b. PER-SHIP AGGREGATION + ADVERSARIAL VALIDATION (features only)\n")
q=f"""select ship_id,
  '{ 'AS' }' as sea_placeholder,
  count(*) n_raw,
  count(distinct ts) n_dedup,
  avg(rssi) rssi_mean, median(rssi) rssi_med,
  avg(wind_speed) wind_mean, avg(wave_height) wave_mean,
  avg(current_speed) cur_mean, avg(dist_shore_km) dshore_mean,
  avg(depth_m) depth_mean, avg(sog) sog_mean, max(sog) sog_max,
  avg(is_night) night_frac
from read_parquet('{WS}/train_pings.parquet') group by ship_id order by ship_id"""

AS = con.execute(q).df(); 
q2=f"""select ship_id,
  count(*) n_raw, count(distinct ts) n_dedup,
  avg(rssi) rssi_mean, median(rssi) rssi_med,
  avg(wind_speed) wind_mean, avg(wave_height) wave_mean,
  avg(current_speed) cur_mean, avg(dist_shore_km) dshore_mean,
  avg(depth_m) depth_mean, avg(sog) sog_mean, max(sog) sog_max,
  avg(is_night) night_frac
from read_parquet('{WS}/unlabelled_pings.parquet') group by ship_id order by ship_id"""
BB1=con.execute(q2).df()
q3=f"""select ship_id,
  count(*) n_raw, count(distinct ts) n_dedup,
  avg(rssi) rssi_mean, median(rssi) rssi_med,
  avg(wind_speed) wind_mean, avg(wave_height) wave_mean,
  avg(current_speed) cur_mean, avg(dist_shore_km) dshore_mean,
  avg(depth_m) depth_mean, avg(sog) sog_mean, max(sog) sog_max,
  avg(is_night) night_frac
from read_parquet('{WS}/test_pings.parquet') group by ship_id order by ship_id"""
BB2=con.execute(q3).df()
AS['sea']='AS'; BB1['sea']='BB'; BB2['sea']='BB'
AS=AS.drop(columns=['sea_placeholder'])
BB=pd.concat([BB1,BB2],ignore_index=True)
p(f"per-ship rows: AS={len(AS)} BB={len(BB)}")

feats=['n_raw','n_dedup','rssi_mean','rssi_med','wind_mean','wave_mean','cur_mean',
       'dshore_mean','depth_mean','sog_mean','sog_max','night_frac']
p(f"\n{'feature':12s} | {'AS mean':>9s} | {'BB mean':>9s} | {'AS med':>9s} | {'BB med':>9s} | {'std_AS':>8s} | {'std_BB':>8s}")
for f in feats:
    p(f"{f:12s} | {AS[f].mean():9.3f} | {BB[f].mean():9.3f} | {AS[f].median():9.3f} | {BB[f].median():9.3f} | {AS[f].std():8.3f} | {BB[f].std():8.3f}")

# Adversarial validation: LightGBM AS vs BB, features only
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
X = pd.concat([AS[feats],BB[feats]],ignore_index=True).fillna(0)
y = np.r_[np.zeros(len(AS)),np.ones(len(BB))]
skf=StratifiedKFold(5,shuffle=True,random_state=20261210)
oof=np.zeros(len(y)); imps=np.zeros(len(feats))
for tr,va in skf.split(X,y):
    m=LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,verbose=-1,n_jobs=6,random_state=20261210,deterministic=True,force_row_wise=True)
    m.fit(X.iloc[tr],y[tr])
    oof[va]=m.predict_proba(X.iloc[va])[:,1]
    imps+=m.feature_importances_
auc=roc_auc_score(y,oof)
p(f"\n### Adversarial validation AUC (AS vs BB), 5-fold, per-ship features only")
p(f"AUC = {auc:.4f}   (0.5 = indistinguishable, >0.7 = strong shift)")
order=np.argsort(-imps)
p("\nfeature importance (top 6):")
for i in order[:6]:
    p(f"  {feats[i]:12s} {imps[i]:8.0f}  ({100*imps[i]/imps.sum():.1f}%)")

con.close()
open(ROOT / "work/reports/a2_part5b_output.txt","w").write("\n".join(out))
