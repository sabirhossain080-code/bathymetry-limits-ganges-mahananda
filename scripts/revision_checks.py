#!/usr/bin/env python3
"""
Extra checks for the bathymetry manuscript. Run on the computer that holds the raw data.

  python revision_checks.py --train  <.../v2_ug_mh_multisensor_leakfree.parquet> \
                            --lower  <.../v2_lg_multisensor_leakfree.parquet> \
                            --module <.../cons_paperB_01_bathymetry_limits_cv.py> \
                            --out    revision_checks_output

Needs: numpy pandas scipy scikit-learn lightgbm pyarrow. Does not need torch.

A  Tuning: does nested tuning lift the tree models above constant depth?
B  Timing: do predictors from the 2023 dry season only (the survey season) do better?
C  Noise: spread of surveyed water level, and of depth among sections on one node.
D  Blocks: position, size and depth of each cross-validation block.
E  Transfer: constant depth from the mean instead of the median.
F  Water-level offset and rescaling of the saved predictions (needs --oof, the file
   paperB_oof_noncircular_predictions.csv of the final run; can be run with --oof alone).

Held-out blocks are never used to choose settings.
"""
import argparse, ast, itertools, json, os, pathlib
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import wilcoxon

SEED = 2026
DEFAULT = dict(n_estimators=220, learning_rate=0.04, num_leaves=15, min_child_samples=20,
               subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0)
GRID = [dict(DEFAULT, n_estimators=n, num_leaves=l, min_child_samples=m, reg_lambda=r)
        for n, l, m, r in itertools.product((60, 220, 500), (4, 15, 31), (10, 40), (2.0, 20.0))]
DRY2023 = ["s2_wet_width_med", "s2_wet_m10_med", "s2_wet_width_std", "s2_n_threads_med",
           "s2_char_width_med", "s2_char_frac_med", "s1_W_dry_med", "s1_vv_dry_p50", "s1_vh_dry_p50",
           "phys_log10_s2_width", "phys_s2_depth_prior", "phys_s2_area_prior",
           "g800_s2_width_mean", "g3500_s2_width_mean"]


def load_module_parts(path):
    """Take constants and data functions from the analysis module without importing torch."""
    want = {"apply_survey_independent_geoid", "add_derived_features", "apply_monotonic_wse_qc"}
    ns = {"np": np, "pd": pd, "os": os, "pathlib": pathlib}
    from sklearn.isotonic import IsotonicRegression
    ns["IsotonicRegression"] = IsotonicRegression
    for node in ast.parse(pathlib.Path(path).read_text()).body:
        const = isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets)
        if const or (isinstance(node, ast.FunctionDef) and node.name in want):
            try:
                exec(compile(ast.Module([node], []), str(path), "exec"), ns)
            except Exception:
                if not const:
                    raise
    missing = (want | {"SHIFT_INV_FEATS", "DELTA_SOB_FROM_EGM2008_M", "WSE_QC_TOL_M"}) - set(ns)
    if missing:
        raise SystemExit(f"Not found in module: {sorted(missing)}")
    return ns


def fit_predict(params, X, y, Xt):
    m = lgb.LGBMRegressor(**params, random_state=SEED, verbose=-1, n_jobs=-1)
    return np.maximum(0.25, m.fit(X, y).predict(Xt))


def cv_predict(df, feats, tune):
    X, y, b = df[feats].values, df["D"].values, df["spatial_block"].values
    out, chosen = np.zeros(len(df)), {}
    for blk in np.unique(b):
        te = b == blk
        params = DEFAULT
        if tune:
            inner = [v for v in np.unique(b) if v != blk]
            score = []
            for g in GRID:
                e = []
                for v in inner:
                    va, tr = b == v, (~te) & (b != v)
                    e.append(np.mean(np.abs(y[va] - fit_predict(g, X[tr], y[tr], X[va]))))
                score.append(np.mean(e))
            params = GRID[int(np.argmin(score))]
            chosen[str(blk)] = {k: params[k] for k in ("n_estimators", "num_leaves", "min_child_samples", "reg_lambda")}
        out[te] = fit_predict(params, X[~te], y[~te], X[te])
    return out, chosen


def compare(df, pred, base, label, regime):
    y, b = df["D"].values, df["spatial_block"].values
    d = np.array([np.mean(np.abs(y[b == k] - pred[b == k])) - np.mean(np.abs(y[b == k] - base[b == k])) for k in np.unique(b)])
    rng = np.random.default_rng(SEED)
    lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
    return dict(regime=regime, model=label, n=len(df), R2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2),
                MAE_m=np.mean(np.abs(y - pred)), MAE_constant_m=np.mean(np.abs(y - base)), blocks_better=int((d < 0).sum()),
                mean_diff_m=d.mean(), CI_lo_m=lo, CI_hi_m=hi, wilcoxon_p=wilcoxon(d).pvalue)


def check_saved_predictions(path, out):
    """F: does removing the survey-minus-SWOT level offset, or rescaling, give the models depth skill?"""
    d = pd.read_csv(path); d["D"] = d["D_survey_m"]
    b, y = d["spatial_block"].values, d["D"].values
    off = (d["wse_survey_est_m"] - d["swot_wse_p10_clean"]).values
    h, m4, z5 = d["swot_wse_p10_clean"].values, d["D_M4_ShiftInv_PI_LGB"].values, d["z_M5b_PI_RiverGNN"].values

    def held(v, f, river=False):
        p = np.zeros(len(d))
        for k in np.unique(b):
            te = b == k
            tr = ~te & ((d["river"].values == d["river"].values[te][0]) if river else True)
            p[te] = f(v[tr])
        return p

    def rescaled(x):
        p = np.zeros(len(d))
        for k in np.unique(b):
            te = b == k
            s, i = np.polyfit(x[~te], y[~te], 1); p[te] = i + s * x[te]
        return p
    base = held(y, np.mean)
    hyb = lambda o: (m4 + np.maximum(0.25, h + o - z5)) / 2
    rows = [compare(d, p, base, l, "dual") for l, p in [
        ("Constant depth, median", held(y, np.median)), ("M6 as published", d["D_M6_Hybrid_50_50"].values),
        ("M6, offset from training blocks of the same river", hyb(held(off, np.mean, True))),
        ("M6, true surveyed water level", hyb(off)),
        ("M4 rescaled on training blocks", rescaled(m4)), ("M6 rescaled on training blocks", rescaled(d["D_M6_Hybrid_50_50"].values))]]
    t = pd.DataFrame(rows).round(3); t.to_csv(out / "F_offset_and_rescaling.csv", index=False); print(t.to_string())


def main():
    a = argparse.ArgumentParser()
    for k in ("train", "lower", "module", "oof"):
        a.add_argument("--" + k)
    a.add_argument("--out", default="revision_checks_output")
    a.add_argument("--regimes", default="dual,swot,all", help="any of dual,swot,all")
    a = a.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.oof:
        check_saved_predictions(a.oof, out)
    if not (a.train and a.lower and a.module):
        if not a.oof:
            raise SystemExit("Give --train, --lower and --module, or --oof")
        return
    P = load_module_parts(a.module)

    def prep(path):
        d = P["add_derived_features"](P["apply_survey_independent_geoid"](pd.read_parquet(path), P["DELTA_SOB_FROM_EGM2008_M"]))
        d["D"] = d["sv_d_mean_m"].astype(float)
        return d
    df, low = prep(a.train), prep(a.lower)
    df, _ = P["apply_monotonic_wse_qc"](df, tol_m=P["WSE_QC_TOL_M"])
    low = low[low["swot_wse_p10_clean"].between(0, 12) & low["s2_wet_width_med"].notna() & low["z_bed_wet_m"].notna()]
    full = [c for c in P["SHIFT_INV_FEATS"] if c in df and c in low]
    nodup = [c for c in full if c != "swot_wse_range"]
    dry = [c for c in DRY2023 if c in df]
    print(f"{len(full)} predictors, {len(nodup)} without the duplicate, {len(dry)} from the 2023 dry season")
    sub = {"dual": df[df["qc_pass_both"]], "swot": df[df["qc_pass_swot"]], "all": df}

    rows, picks = [], {}
    for r in a.regimes.split(","):
        d = sub[r].reset_index(drop=True); b = d["spatial_block"].values
        base = np.zeros(len(d))
        for k in np.unique(b):
            base[b == k] = d["D"].values[b != k].mean()
        for label, feats, tune in [("M4 fixed settings", full, False), ("M4 without duplicate", nodup, False),
                                   ("A: M4 nested tuning", nodup, True), ("B: dry season 2023, fixed", dry, False),
                                   ("B: dry season 2023, tuned", dry, True)]:
            pred, ch = cv_predict(d, feats, tune)
            rows.append(compare(d, pred, base, label, r)); picks[f"{r} | {label}"] = ch
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).round(4).to_csv(out / "A_B_tuning_and_timing.csv", index=False)
    (out / "A_chosen_settings.json").write_text(json.dumps(picks, indent=1))

    rows = []
    for r in ("dual", "swot", "all"):
        for riv, g in sub[r].groupby("river"):
            within = np.sqrt(((g["D"] - g.groupby("node_id")["D"].transform("mean")) ** 2).sum() / (len(g) - g["node_id"].nunique()))
            res = g["qc_sv_resid_m"].dropna()
            rows.append(dict(regime=r, river=riv, sections=len(g), nodes=g["node_id"].nunique(), depth_sd_m=g["D"].std(),
                             within_node_sd_m=within, attainable_R2=1 - within ** 2 / g["D"].var(),
                             water_level_resid_sd_m=res.std(), water_level_resid_mad_m=(res - res.median()).abs().median()))
    pd.DataFrame(rows).round(3).to_csv(out / "C_noise.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())

    rows = []
    for riv, g in df.groupby("river"):
        top = g["node_dist_out"].max()
        for k, q in g[g["qc_pass_both"]].groupby("spatial_block"):
            km = (top - q["node_dist_out"]) / 1000
            rows.append(dict(block=k, sections=len(q), km_start=km.min(), km_end=km.max(), mean_depth_m=q["D"].mean(), sd_depth_m=q["D"].std()))
    pd.DataFrame(rows).round(2).to_csv(out / "D_blocks.csv", index=False); print(pd.DataFrame(rows).round(2).to_string())

    q = sub["dual"]; ug = q.loc[q["river"].str.startswith("Upper"), "D"]; y = low["D"].values; z = (low["wse_survey_est_m"] - low["D"]).values
    rows = []
    for label, c in [("Upper Ganges median (used)", ug.median()), ("Upper Ganges mean", ug.mean()), ("Mean of both rivers", q["D"].mean())]:
        zh = low["swot_wse_p10_clean"].values - c
        rows.append(dict(constant=label, depth_m=c, depth_MAE_m=np.mean(np.abs(y - c)), depth_R2=1 - np.sum((y - c) ** 2) / np.sum((y - y.mean()) ** 2),
                         bed_MAE_m=np.mean(np.abs(z - zh)), bed_R2=1 - np.sum((z - zh) ** 2) / np.sum((z - z.mean()) ** 2)))
    pd.DataFrame(rows).round(3).to_csv(out / "E_transfer_constant.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
    print("Done. Send back the folder:", out)


if __name__ == "__main__":
    main()
