import glob, warnings, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
CC = "/root/autodl-tmp/cache/_chronos2_shared_cache_v5"
PC = "/root/autodl-tmp/cache/_prep_cache_v7"
RMAX = 125.0
CFG = [("FD001",0.1,42),("FD001",0.1,43),("FD001",0.1,44),
       ("FD001",0.3,42),("FD001",0.3,43),("FD001",0.3,44),("FD001",1.0,42),
       ("FD002",1.0,42),("FD003",1.0,42),("FD004",1.0,42),
       ("FD002",0.1,42),("FD003",0.1,42),("FD004",0.1,42),("FD004",0.1,43)]
def pool(a):
    a = a.astype(np.float32)
    return a if a.ndim == 2 else a.mean(axis=(1, 2))
def find(d, toks, excl=()):
    c = [p for p in glob.glob(d + "/*.npz")
         if all(t in p for t in toks) and not any(e in p for e in excl)]
    assert len(c) == 1, (toks, c)
    return c[0]
def nasa(d):
    d = np.asarray(d, float)
    return float(np.where(d > 0, np.exp(d / 13) - 1, np.exp(-d / 10) - 1).sum())
rows = []
for sub, frac, seed in CFG:
    ft = "f%g" % frac
    sd = [] if frac >= 1.0 else ["seed%d" % seed]
    X = pool(np.load(find(CC, [sub,"train",ft] + sd + ["w30","condnorm"], ["both"]))["features"])
    Xt = pool(np.load(find(CC, [sub,"test","condnorm"], ["both"]))["features"])
    z = np.load(find(PC, [sub, ft + "_"] + sd + ["cn_k6"]))
    y, yt = z["ytr"].astype(float), z["yte"].astype(float)
    assert len(X) == len(y)
    sc = StandardScaler().fit(X)
    m = RidgeCV(alphas=np.logspace(-2,4,13), cv=5).fit(sc.transform(X), y)
    p = np.clip(m.predict(sc.transform(Xt)), 0, RMAX)
    d = p - yt
    rows.append(dict(subset=sub, fraction=frac, seed=seed, n_train=len(y),
        RMSE=float(np.sqrt((d**2).mean())), MAE=float(np.abs(d).mean()),
        NASA=nasa(d), NASA_per_engine=nasa(d)/len(yt), R2=float(r2_score(yt,p)),
        late_ratio=float((p > yt).mean()), alpha=float(m.alpha_), dim=int(X.shape[1])))
out = pd.DataFrame(rows)
out.to_csv("/root/autodl-tmp/probe_results.csv", index=False)
print(out.round(4).to_string(index=False))
