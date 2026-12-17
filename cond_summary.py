import pandas as pd

t = pd.read_csv("/root/autodl-tmp/cond_rows.csv")

def mode(s):
    for m in ["chronos_bilstm", "lstm_backbone", "linear_probe"]:
        if m in str(s):
            return m
    return "?"

t["mode"] = t.tag.map(mode)
g = (t.groupby(["subset", "mode", "cond"])
      .agg(n_runs=("rmse", "size"), n_eng=("n", "max"), RMSE=("rmse", "mean"),
           sd=("rmse", "std"), MAE=("mae", "mean"), NASA=("nasa", "mean"))
      .reset_index())
g["NASA_eng"] = g.NASA / g.n_eng
for (sub, m), gg in g.groupby(["subset", "mode"]):
    i = gg.RMSE.idxmax()
    print("%-6s %-15s n_cond=%d best=%.3f worst=%.3f gap=%.3f worst=%s NASA_eng=%.2f"
          % (sub, m, len(gg), gg.RMSE.min(), gg.RMSE.max(), gg.RMSE.max() - gg.RMSE.min(),
             gg.loc[i, "cond"], gg.loc[i, "NASA_eng"]))
    print(gg[["cond", "n_eng", "RMSE", "MAE", "NASA_eng"]].round(3).to_string(index=False))
    print()
