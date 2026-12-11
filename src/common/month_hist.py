import numpy as np
import pandas as pd

LO, HI, BINS = -8.0, 0.0, 1600


def _bin_index(log_p):
    return np.clip(np.floor((log_p - LO) / (HI - LO) * BINS), 0, BINS - 1).astype(int)


def spark_month_hist(scored, p="p", label="label", period="period"):
    from pyspark.sql import functions as F
    lp = F.log10(F.greatest(F.col(p), F.lit(10 ** LO)))
    b = F.least(F.greatest(F.floor((lp - F.lit(LO)) / F.lit(HI - LO) * F.lit(BINS)), F.lit(0)), F.lit(BINS - 1))
    return (scored.select(F.col(period).alias("period"), F.col(label).cast("int").alias("label"),
                          b.cast("int").alias("bin"), F.col(p).alias("p"))
                  .groupBy("period", "label", "bin")
                  .agg(F.count("*").alias("n"), F.sum("p").alias("sum_p"), F.sum(F.col("p") * F.col("p")).alias("sum_p2")))


def pandas_month_hist(df, p="p", label="label", period="period"):
    x = pd.DataFrame({"period": df[period].values, "label": df[label].astype(int).values,
                      "bin": _bin_index(np.log10(np.maximum(df[p].values, 10 ** LO))), "p": df[p].values})
    x["p2"] = x["p"] ** 2
    return (x.groupby(["period", "label", "bin"])
             .agg(n=("p", "size"), sum_p=("p", "sum"), sum_p2=("p2", "sum")).reset_index())


def to_arrays(h):
    months = np.sort(h["period"].unique())
    mi = pd.Index(months).get_indexer(h["period"])
    arr = {k: np.zeros((len(months), 2, BINS)) for k in ("n", "sum_p", "sum_p2")}
    for k in arr:
        np.add.at(arr[k], (mi, h["label"].values, h["bin"].values), h[k].values)
    return months, arr


def metrics(n, sum_p, sum_p2):
    n0, n1 = n[..., 0, :], n[..., 1, :]
    N0, N1 = n0.sum(-1), n1.sum(-1)
    below0 = np.cumsum(n0, -1) - n0
    auc = (n1 * (below0 + 0.5 * n0)).sum(-1) / (N1 * N0)
    ks = np.abs(np.cumsum(n0, -1) / N0[..., None] - np.cumsum(n1, -1) / N1[..., None]).max(-1)
    sq = sum_p2[..., 0, :].sum(-1) + (sum_p2[..., 1, :] - 2 * sum_p[..., 1, :] + n1).sum(-1)
    brier = sq / (N0 + N1)
    pred_over_actual = sum_p.sum((-1, -2)) / N1
    return {"auc": auc, "ks": ks, "brier": brier, "pred_over_actual": pred_over_actual, "events": N1, "rows": N0 + N1}


def block_weights(n_months, B, block, rng):
    block = max(1, min(block, n_months))
    k = int(np.ceil(n_months / block))
    starts = rng.integers(0, n_months - block + 1, size=(B, k))
    idx = (starts[..., None] + np.arange(block)).reshape(B, -1)[:, :n_months]
    w = np.zeros((B, n_months))
    np.add.at(w, (np.repeat(np.arange(B), idx.shape[1]), idx.ravel()), 1)
    return w


def compare(h_base, h_new, B=2000, block=6, seed=0, months=None):
    mb, ab = to_arrays(h_base)
    mn, an = to_arrays(h_new)
    common = np.intersect1d(mb, mn)
    if months is not None:
        common = common[(common >= np.datetime64(months[0])) & (common <= np.datetime64(months[1]))]
    ib, inew = pd.Index(mb).get_indexer(common), pd.Index(mn).get_indexer(common)
    sel = lambda arr, ix: {k: v[ix] for k, v in arr.items()}
    ab, an = sel(ab, ib), sel(an, inew)
    point_b = metrics(*(ab[k].sum(0) for k in ("n", "sum_p", "sum_p2")))
    point_n = metrics(*(an[k].sum(0) for k in ("n", "sum_p", "sum_p2")))
    w = block_weights(len(common), B, block, np.random.default_rng(seed))
    boot_b, boot_n = {}, {}
    for c in range(0, B, 200):
        wc = w[c:c + 200]
        for arr, acc in ((ab, boot_b), (an, boot_n)):
            for m, v in metrics(*(np.tensordot(wc, arr[k], axes=(1, 0)) for k in ("n", "sum_p", "sum_p2"))).items():
                acc.setdefault(m, []).append(v)
    boot_b = {m: np.concatenate(v) for m, v in boot_b.items()}
    boot_n = {m: np.concatenate(v) for m, v in boot_n.items()}
    out = {"months": int(len(common)), "first_month": str(common[0])[:10], "last_month": str(common[-1])[:10],
           "events": int(point_b["events"]), "block_months": block, "resamples": B}
    for m in ("auc", "ks", "brier", "pred_over_actual"):
        d = boot_n[m] - boot_b[m]
        if m == "brier":
            better = d < 0
        elif m == "pred_over_actual":
            better = np.abs(np.log(boot_n[m])) < np.abs(np.log(boot_b[m]))
        else:
            better = d > 0
        out[m] = {"base": float(point_b[m]), "new": float(point_n[m]), "diff": float(point_n[m] - point_b[m]),
                  "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                  "share_new_better": float(np.nanmean(better))}
    return out
