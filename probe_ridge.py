import sys, glob, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

CC = "/root/autodl-tmp/cache/_chronos2_shared_cache_v5"
PC = "/root/autodl-tmp/cache/_prep_cache_v7"
RMAX = 125.0

def nasa_eng(d):
    d = np.asarray(d, float)
    return float(np.where(d > 0, np.exp(d / 13.0) - 1, np.exp(-d / 10.0) - 1).mean())

def pool(a):
    a = a.astype(np.float32)
    return a if a.ndim == 2 else a.mean(axis=(1, 2))

def find_one(d, toks, excl=()):
    c = [p for p in glob.glob(d + "/*.npz")
         if all(t in p for t in toks) and not any(e in p for e in excl)]
    if len(c) == 1:
        return c[0]
    print("  !! match", len(c), toks, [p.split('/')[-1] for p in c][:5])
    return None

def run(sub, frac, seed):
    f = float(frac)
    ft = "f%g" % f
    sd = [] if f >= 1.0 else ["seed%d" % seed]
    tr = find_one(CC, [sub, "train", ft] + sd + ["w30", "condnorm"], ["both"])
    te = find_one(CC, [sub, "test", "condnorm"], ["both"])
    lb = find_one(PC, [sub, ft + "_"] + sd + ["cn_k6"])
    if not (tr and te and lb):
        return
    Xtr, Xte = pool(np.load(tr)["features"]), pool(np.load(te)["features"])
    z = np.load(lb)
    ytr, yte = z["ytr"].astype(float), z["yte"].astype(float)
    if len(Xtr) != len(ytr):
        print("  !! rows", Xtr.shape, ytr.shape); return
    sc = StandardScaler().fit(Xtr)
    m = RidgeCV(alphas=np.logspace(-2, 4, 13), cv=5).fit(sc.transform(Xtr), ytr)
    p = np.clip(m.predict(sc.transform(Xte)), 0, RMAX)
    d = p - yte
    print("%s f%-4s s%d RMSE=%.3f MAE=%.3f NASA=%8.2f eng=%7.4f R2=%+.4f late=%.2f n=%d dim=%d a=%.2g"
          % (sub, frac, seed, float(np.sqrt((d ** 2).mean())), float(np.abs(d).mean()),
             nasa_eng(d) * len(yte), nasa_eng(d), r2_score(yte, p), float((p > yte).mean()), len(yte), Xtr.shape[1], m.alpha_))

for a in sys.argv[1:]:
    s, f, sd = a.split(":")
    run(s, f, int(sd))
