import glob, os
import numpy as np, pandas as pd

DATA = "/root/cmapss_run/data/cmapss"
ROOT = "/root/autodl-tmp/out_final"

def cond_map(sub):
    d = pd.read_csv(f"{DATA}/test_{sub}.txt", sep=r"\s+", header=None)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()].iloc[:, :5].copy()
    d.columns = ["unit", "cycle", "os1", "os2", "os3"]
    d["unit"] = d["unit"].astype(int); d["cycle"] = d["cycle"].astype(int)
    d["cond"] = (d.os1.round(0).astype(int).astype(str) + "|" + (d.os2.round(2) + 0.0).astype(str)
                 + "|" + d.os3.round(0).astype(int).astype(str))
    return d[["unit", "cycle", "cond"]]

def nasa(e):
    e = np.asarray(e, float)
    return float(np.sum(np.where(e < 0, np.exp(-e / 13.) - 1., np.exp(e / 10.) - 1.)))

rows = []
for d in sorted(glob.glob(f"{ROOT}/*/")):
    ar = os.path.join(d, "all_runs.csv")
    if not os.path.exists(ar):
        continue
    sub = pd.read_csv(ar)["subset"].iloc[0]
    cm = cond_map(sub)
    for f in sorted(glob.glob(os.path.join(d, "**", "per_engine*.csv"), recursive=True)):
        m = pd.read_csv(f)
        if not {"unit", "cycle", "true_RUL", "pred_RUL"} <= set(m.columns):
            continue
        m["unit"] = m["unit"].astype(int); m["cycle"] = m["cycle"].astype(int)
        j = m.merge(cm, on=["unit", "cycle"], how="left")
        miss = int(j["cond"].isna().sum())
        if miss:
            print(f"[warn] {os.path.basename(d.rstrip('/'))}/{os.path.basename(f)}: {miss} rows unmatched")
        for c, g in j.dropna(subset=["cond"]).groupby("cond"):
            e = g["pred_RUL"].to_numpy() - g["true_RUL"].to_numpy()
            rows.append(dict(subset=sub, tag=os.path.basename(os.path.dirname(f)), cond=c, n=len(g),
                             rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                             nasa=nasa(e)))

t = pd.DataFrame(rows)
t.to_csv("/root/autodl-tmp/cond_rows.csv", index=False)
g = (t.groupby(["subset", "cond"])
      .agg(n_runs=("rmse", "size"), n_eng=("n", "max"), RMSE=("rmse", "mean"),
           RMSE_sd=("rmse", "std"), MAE=("mae", "mean"), NASA=("nasa", "mean"))
      .reset_index())
g["NASA_per_eng"] = g.NASA / g.n_eng
pd.set_option("display.width", 220)
print(g.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
g.to_csv("/root/autodl-tmp/cond_table.csv", index=False)
print("\nconditions per subset:")
print(g.groupby("subset")["cond"].nunique())

print("\n--- best / worst / gap ---")
for sub, gg in g.groupby("subset"):
    i = gg.RMSE.idxmax()
    print("%-6s n_cond=%d  best=%.3f  worst=%.3f  gap=%.3f  worst_NASA_eng=%.3f"
          % (sub, len(gg), gg.RMSE.min(), gg.RMSE.max(), gg.RMSE.max() - gg.RMSE.min(),
             gg.loc[i, "NASA_per_eng"]))
