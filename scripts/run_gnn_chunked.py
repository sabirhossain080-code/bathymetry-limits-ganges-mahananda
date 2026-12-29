"""
Per-fold checkpointed runner for Paper B nested spatial-CV GNN retuning.
Imports exact model, data, grid, and evaluation definitions from run_gnn_nested_retune.py
so each outer fold (~4-5.5 min on 2 CPUs) completes cleanly under the 10-minute command timeout
without modifying or overwriting any existing file.
"""

import argparse
import json
import os
import pathlib
import platform
import sys
import time
import warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.metrics import mean_absolute_error

OUT_DIR = pathlib.Path("/home/antigravity/swot_ganges_bathymetry/PaperB_GNN_retune")
CACHE_DIR = OUT_DIR / "_fold_cache"
sys.path.insert(0, str(OUT_DIR))

import run_gnn_nested_retune as base


def run_single_outer_fold(fold_idx: int):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"fold_{fold_idx}.json"
    if cache_path.exists():
        print(f"STOP: {cache_path} already exists; refusing to overwrite.", flush=True)
        sys.exit(1)

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")

        df_tr, feats_all = base.load_qc_dataset()
        X_all = df_tr[feats_all].values
        H_all = base.get_H(df_tr)
        w_s2_all = np.maximum(base.S2_WIDTH_FLOOR_M, df_tr["s2_wet_width_med"].fillna(df_tr["node_p_width"]).values)
        lAp_all = np.log10(w_s2_all * 0.28 * (w_s2_all ** 0.35))
        y_z = df_tr["z_bed_survey_m"].values
        y_D = df_tr["D_survey_m"].values
        y_lA = df_tr["log10_A_survey"].values
        h10 = df_tr["swot_wse_p10_clean"].values
        blocks = df_tr["spatial_block"].values
        uniq_blocks = sorted(np.unique(blocks))
        rivers = df_tr["river"].values
        dists = df_tr["node_dist_out"].values

        b_out = uniq_blocks[fold_idx]
        te_out = (blocks == b_out)
        tr_out = ~te_out
        inner_blocks = [bb for bb in uniq_blocks if bb != b_out]
        te_indices = np.where(te_out)[0].tolist()

        # Baselines on outer fold (exact cons_paperB_01 formulas)
        d_pool = float(np.mean(y_D[tr_out]))
        d_n0 = np.full(int(te_out.sum()), d_pool)
        z_n0 = h10[te_out] - d_pool

        w_n0, c_n0 = base.fit_convex_n0_anchor(H_all[tr_out], y_z[tr_out], d_pool)
        h_anc_n0 = H_all[te_out] @ w_n0
        z_n0a = h_anc_n0 - c_n0
        d_n0a = np.full(int(te_out.sum()), d_pool)
        dsw_n0a = h10[te_out] - z_n0a

        # Strictly isolated inner splits (held-out b_out completely excluded)
        inner_packs = {}
        for b_in in inner_blocks:
            in_val = (blocks == b_in)
            in_tr = tr_out & (~in_val)
            assert not np.any(in_tr & te_out) and not np.any(in_val & te_out)
            inner_packs[b_in] = (
                in_val,
                base.prepare_split_tensors(
                    X_all[in_tr], H_all[in_tr], lAp_all[in_tr], y_z[in_tr], y_lA[in_tr],
                    dists[in_tr], rivers[in_tr], w_s2_all[in_tr],
                    X_all[in_val], H_all[in_val], lAp_all[in_val], dists[in_val], rivers[in_val]
                )
            )

        outer_pack = base.prepare_split_tensors(
            X_all[tr_out], H_all[tr_out], lAp_all[tr_out], y_z[tr_out], y_lA[tr_out],
            dists[tr_out], rivers[tr_out], w_s2_all[tr_out],
            X_all[te_out], H_all[te_out], lAp_all[te_out], dists[te_out], rivers[te_out]
        )

        model_specs = [
            ("M5a_RiverGNN_Raw", False, 0.0, 0.0, 0.0, 0),
            ("M5b_PI_RiverGNN", True, 0.05, 0.10, 0.05, 100),
        ]

        tuning_rows = []
        chosen_rows = []
        preds_out = {}

        for m_name, use_anc, ls, lb, lc, seed_base in model_specs:
            best_score = float("inf")
            best_cfg = None
            orig_score = None

            for cfg in base.GRID:
                block_maes_d = []
                block_maes_z = []
                for b_in in inner_blocks:
                    in_val, pack = inner_packs[b_in]
                    seed_in = base.SEED + seed_base + int(b_in[-1])
                    z_val, _, _, _, _ = base.fit_gnn_from_tensors(
                        pack, use_anchor=use_anc, lam_smooth=ls, lam_bound=lb, lam_cont=lc,
                        hid=cfg["hid"], dropout=cfg["dropout"], weight_decay=cfg["weight_decay"],
                        epochs=cfg["epochs"], lr=cfg["lr"], seed=seed_in
                    )
                    d_val = h10[in_val] - z_val
                    block_maes_d.append(float(mean_absolute_error(y_D[in_val], d_val)))
                    block_maes_z.append(float(mean_absolute_error(y_z[in_val], z_val)))

                mean_blk_mae_d = float(np.mean(block_maes_d))
                sd_blk_mae_d = float(np.std(block_maes_d, ddof=1))
                mean_blk_mae_z = float(np.mean(block_maes_z))
                is_orig = (
                    cfg["hid"] == base.ORIG_CFG["hid"]
                    and cfg["dropout"] == base.ORIG_CFG["dropout"]
                    and cfg["weight_decay"] == base.ORIG_CFG["weight_decay"]
                    and cfg["epochs"] == base.ORIG_CFG["epochs"]
                )
                if is_orig:
                    orig_score = mean_blk_mae_d

                tuning_rows.append(dict(
                    model=m_name,
                    outer_block=b_out,
                    config_id=cfg["config_id"],
                    hid=cfg["hid"],
                    dropout=cfg["dropout"],
                    weight_decay=cfg["weight_decay"],
                    epochs=cfg["epochs"],
                    lr=cfg["lr"],
                    is_original_setting=is_orig,
                    inner_mean_block_depth_MAE_m=round(mean_blk_mae_d, 6),
                    inner_sd_block_depth_MAE_m=round(sd_blk_mae_d, 6),
                    inner_mean_block_bed_MAE_m=round(mean_blk_mae_z, 6),
                ))

                if mean_blk_mae_d < best_score:
                    best_score = mean_blk_mae_d
                    best_cfg = cfg

            chosen_rows.append(dict(
                model=m_name,
                outer_block=b_out,
                config_id=best_cfg["config_id"],
                hid=best_cfg["hid"],
                dropout=best_cfg["dropout"],
                weight_decay=best_cfg["weight_decay"],
                epochs=best_cfg["epochs"],
                lr=best_cfg["lr"],
                is_original_setting=(
                    best_cfg["hid"] == base.ORIG_CFG["hid"]
                    and best_cfg["dropout"] == base.ORIG_CFG["dropout"]
                    and best_cfg["weight_decay"] == base.ORIG_CFG["weight_decay"]
                    and best_cfg["epochs"] == base.ORIG_CFG["epochs"]
                ),
                best_inner_mean_block_depth_MAE_m=round(best_score, 6),
                orig_inner_mean_block_depth_MAE_m=round(orig_score, 6),
                inner_gain_vs_orig_m=round(best_score - orig_score, 6),
            ))

            # Outer refit with exact 2-seed ensemble and seed formula from cons_paperB_01
            z_ens, d_inc_ens, anc_ens = [], [], []
            for sd_off in [0, 1]:
                seed_out = base.SEED + seed_base + sd_off * 17 + int(b_out[-1])
                zp, dp, _, ancp, _ = base.fit_gnn_from_tensors(
                    outer_pack, use_anchor=use_anc, lam_smooth=ls, lam_bound=lb, lam_cont=lc,
                    hid=best_cfg["hid"], dropout=best_cfg["dropout"],
                    weight_decay=best_cfg["weight_decay"], epochs=best_cfg["epochs"],
                    lr=best_cfg["lr"], seed=seed_out
                )
                z_ens.append(zp)
                d_inc_ens.append(dp)
                anc_ens.append(ancp)
            z_pred = np.mean(z_ens, axis=0)
            d_pred = h10[te_out] - z_pred
            preds_out[m_name] = dict(
                z=[float(v) for v in z_pred],
                D=[float(v) for v in d_pred],
                d_inc=[float(v) for v in np.mean(d_inc_ens, axis=0)],
                h_anc=[float(v) for v in np.mean(anc_ens, axis=0)],
            )

        elapsed = time.perf_counter() - t0
        warns = [f"{w.category.__name__}: {w.message} ({w.filename}:{w.lineno})" for w in w_list]

    payload = dict(
        fold_idx=fold_idx,
        outer_block=b_out,
        te_indices=te_indices,
        elapsed_sec=elapsed,
        warnings=warns,
        tuning_rows=tuning_rows,
        chosen_rows=chosen_rows,
        preds_out=preds_out,
        baselines=dict(
            D_n0=[float(v) for v in d_n0],
            z_n0=[float(v) for v in z_n0],
            D_n0a=[float(v) for v in d_n0a],
            Dswot_n0a=[float(v) for v in dsw_n0a],
            z_n0a=[float(v) for v in z_n0a],
            h_anc_n0a=[float(v) for v in h_anc_n0],
        ),
    )
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    c5a, c5b = chosen_rows[0], chosen_rows[1]
    print(
        f"FOLD {fold_idx}/9 ({b_out}) DONE in {elapsed:.1f}s -> {cache_path.name} | "
        f"M5a: h={c5a['hid']} dr={c5a['dropout']} wd={c5a['weight_decay']} ep={c5a['epochs']} (inMAE={c5a['best_inner_mean_block_depth_MAE_m']:.4f}) | "
        f"M5b: h={c5b['hid']} dr={c5b['dropout']} wd={c5b['weight_decay']} ep={c5b['epochs']} (inMAE={c5b['best_inner_mean_block_depth_MAE_m']:.4f})",
        flush=True
    )


def finalize_all():
    out_files = {
        "tuning": OUT_DIR / "tuning_gnn.csv",
        "chosen": OUT_DIR / "chosen_settings_gnn.csv",
        "pred": OUT_DIR / "pred_gnn_tuned.csv",
        "metrics": OUT_DIR / "metrics_gnn.csv",
        "compare": OUT_DIR / "compare_gnn.txt",
        "log": OUT_DIR / "run_log.txt",
    }
    existing = [str(p) for p in out_files.values() if p.exists()]
    if existing:
        print("STOP: Refusing to overwrite existing output file(s):", existing, flush=True)
        sys.exit(1)

    for k in range(10):
        p = CACHE_DIR / f"fold_{k}.json"
        if not p.exists():
            print(f"STOP: Missing fold cache {p}", flush=True)
            sys.exit(1)

    with warnings.catch_warnings(record=True) as w_final:
        warnings.simplefilter("always")

        df_tr, feats_all = base.load_qc_dataset()
        frozen = pd.read_csv(base.FROZEN_OOF_CSV)
        assert list(df_tr["xs_uid"]) == list(frozen["xs_uid"])

        n = len(df_tr)
        y_z = df_tr["z_bed_survey_m"].values
        y_D = df_tr["D_survey_m"].values
        h10 = df_tr["swot_wse_p10_clean"].values
        blocks = df_tr["spatial_block"].values
        rivers = df_tr["river"].values

        oof_z_m5a = np.zeros(n); oof_D_m5a = np.zeros(n)
        oof_z_m5b = np.zeros(n); oof_D_m5b = np.zeros(n)
        oof_h_anc_m5b = np.zeros(n); oof_d_inc_m5b = np.zeros(n)
        oof_D_n0 = np.zeros(n); oof_z_n0 = np.zeros(n)
        oof_D_n0a = np.zeros(n); oof_Dswot_n0a = np.zeros(n); oof_z_n0a = np.zeros(n); oof_h_anc_n0a = np.zeros(n)

        all_tuning_rows = []
        all_chosen_rows = []
        fold_times = {}
        all_warns = []
        seen_idx = set()

        for k in range(10):
            d = json.load(open(CACHE_DIR / f"fold_{k}.json", encoding="utf-8"))
            idx = np.array(d["te_indices"], dtype=int)
            seen_idx.update(idx.tolist())
            fold_times[d["outer_block"]] = d["elapsed_sec"]
            all_warns.extend(d["warnings"])
            all_tuning_rows.extend(d["tuning_rows"])
            all_chosen_rows.extend(d["chosen_rows"])

            oof_z_m5a[idx] = d["preds_out"]["M5a_RiverGNN_Raw"]["z"]
            oof_D_m5a[idx] = d["preds_out"]["M5a_RiverGNN_Raw"]["D"]
            oof_z_m5b[idx] = d["preds_out"]["M5b_PI_RiverGNN"]["z"]
            oof_D_m5b[idx] = d["preds_out"]["M5b_PI_RiverGNN"]["D"]
            oof_d_inc_m5b[idx] = d["preds_out"]["M5b_PI_RiverGNN"]["d_inc"]
            oof_h_anc_m5b[idx] = d["preds_out"]["M5b_PI_RiverGNN"]["h_anc"]

            bl = d["baselines"]
            oof_D_n0[idx] = bl["D_n0"]
            oof_z_n0[idx] = bl["z_n0"]
            oof_D_n0a[idx] = bl["D_n0a"]
            oof_Dswot_n0a[idx] = bl["Dswot_n0a"]
            oof_z_n0a[idx] = bl["z_n0a"]
            oof_h_anc_n0a[idx] = bl["h_anc_n0a"]

        assert len(seen_idx) == n, f"Expected {n} covered indices, got {len(seen_idx)}"
        assert np.max(np.abs(oof_D_n0 - frozen["D_N0_ConstDepth_Pooled"].values)) < 1e-12
        assert np.max(np.abs(oof_z_n0 - frozen["z_N0_ConstDepth_Pooled"].values)) < 1e-12
        assert np.max(np.abs(oof_z_n0a - frozen["z_N0_Anchored_Convex"].values)) < 1e-10

        # 1. tuning_gnn.csv
        pd.DataFrame(all_tuning_rows).to_csv(out_files["tuning"], index=False)

        # 2. chosen_settings_gnn.csv
        pd.DataFrame(all_chosen_rows).to_csv(out_files["chosen"], index=False)

        # 3. pred_gnn_tuned.csv
        pred_df = pd.DataFrame({
            "xs_uid": df_tr["xs_uid"].values,
            "river": rivers,
            "spatial_block": blocks,
            "node_id": df_tr["node_id"].values,
            "node_dist_out": df_tr["node_dist_out"].values,
            "swot_wse_p10_clean": h10,
            "D_survey_m": y_D,
            "z_bed_survey_m": y_z,
            "D_M5a_tuned": oof_D_m5a,
            "z_M5a_tuned": oof_z_m5a,
            "D_M5b_tuned": oof_D_m5b,
            "z_M5b_tuned": oof_z_m5b,
            "h_anchor_M5b_tuned": oof_h_anc_m5b,
            "D_incision_M5b_tuned": oof_d_inc_m5b,
            "D_N0_ConstDepth_Pooled": oof_D_n0,
            "z_N0_ConstDepth_Pooled": oof_z_n0,
            "D_N0_Anchored_Convex": oof_D_n0a,
            "Dswot_N0_Anchored_Convex": oof_Dswot_n0a,
            "z_N0_Anchored_Convex": oof_z_n0a,
            "h_anchor_N0_Convex": oof_h_anc_n0a,
            "D_M5a_frozen_untuned": frozen["D_M5a_RiverGNN_Raw"].values,
            "z_M5a_frozen_untuned": frozen["z_M5a_RiverGNN_Raw"].values,
            "D_M5b_frozen_untuned": frozen["D_M5b_PI_RiverGNN"].values,
            "z_M5b_frozen_untuned": frozen["z_M5b_PI_RiverGNN"].values,
        })
        pred_df.to_csv(out_files["pred"], index=False)

        # 4. metrics_gnn.csv
        ug_m = (rivers == "Upper_Ganges_Padma")
        mh_m = (rivers == "Mahananda")
        all_m = np.ones(n, dtype=bool)
        model_preds = [
            ("N0_ConstDepth_Pooled", oof_D_n0, oof_z_n0),
            ("N0_Anchored_Convex", oof_D_n0a, oof_z_n0a),
            ("N0_Anchored_Convex_Dswot", oof_Dswot_n0a, oof_z_n0a),
            ("M5a_RiverGNN_Raw_FrozenUntuned", frozen["D_M5a_RiverGNN_Raw"].values, frozen["z_M5a_RiverGNN_Raw"].values),
            ("M5b_PI_RiverGNN_FrozenUntuned", frozen["D_M5b_PI_RiverGNN"].values, frozen["z_M5b_PI_RiverGNN"].values),
            ("M5a_RiverGNN_Raw_Tuned", oof_D_m5a, oof_z_m5a),
            ("M5b_PI_RiverGNN_Tuned", oof_D_m5b, oof_z_m5b),
        ]
        metric_rows = []
        for subset_name, mask in [("All_n745", all_m), ("Upper_Ganges_n238", ug_m), ("Mahananda_n507", mh_m)]:
            for m_label, dp, zp in model_preds:
                md = base.eval_metrics(y_D[mask], dp[mask])
                mz = base.eval_metrics(y_z[mask], zp[mask])
                metric_rows.append(dict(
                    Subset=subset_name,
                    n=int(mask.sum()),
                    Model=m_label,
                    Depth_R2=round(md["R2"], 4),
                    Depth_MAE_m=round(md["MAE"], 4),
                    Depth_RMSE_m=round(md["RMSE"], 4),
                    Depth_Bias_m=round(md["Bias"], 4),
                    Depth_r=round(md["r"], 4),
                    Bed_R2=round(mz["R2"], 4),
                    Bed_MAE_m=round(mz["MAE"], 4),
                    Bed_RMSE_m=round(mz["RMSE"], 4),
                    Bed_Bias_m=round(mz["Bias"], 4),
                    Bed_r=round(mz["r"], 4),
                ))
        metrics_df = pd.DataFrame(metric_rows)
        metrics_df.to_csv(out_files["metrics"], index=False)

        # 5. compare_gnn.txt (block bootstrap B=2000 over 10 blocks + two-sided Wilcoxon)
        rng = np.random.default_rng(base.SEED)
        comp_specs = [
            ("Depth (D_survey_m)", "M5a_Tuned vs N0 (ConstDepth_Pooled)", y_D, oof_D_m5a, oof_D_n0),
            ("Depth (D_survey_m)", "M5a_Tuned vs N0-Anchored (D_const)", y_D, oof_D_m5a, oof_D_n0a),
            ("Depth (D_survey_m)", "M5a_Tuned vs N0-Anchored (D_swot = h10 - z_N0a)", y_D, oof_D_m5a, oof_Dswot_n0a),
            ("Depth (D_survey_m)", "M5b_Tuned vs N0 (ConstDepth_Pooled)", y_D, oof_D_m5b, oof_D_n0),
            ("Depth (D_survey_m)", "M5b_Tuned vs N0-Anchored (D_const)", y_D, oof_D_m5b, oof_D_n0a),
            ("Depth (D_survey_m)", "M5b_Tuned vs N0-Anchored (D_swot = h10 - z_N0a)", y_D, oof_D_m5b, oof_Dswot_n0a),
            ("Depth (D_survey_m)", "M5b_Tuned vs M5b_FrozenUntuned", y_D, oof_D_m5b, frozen["D_M5b_PI_RiverGNN"].values),
            ("Depth (D_survey_m)", "M5a_Tuned vs M5a_FrozenUntuned", y_D, oof_D_m5a, frozen["D_M5a_RiverGNN_Raw"].values),
            ("Depth (D_survey_m)", "M5b_FrozenUntuned vs N0 (ConstDepth_Pooled)", y_D, frozen["D_M5b_PI_RiverGNN"].values, oof_D_n0),
            ("Depth (D_survey_m)", "M5b_FrozenUntuned vs N0-Anchored (D_swot)", y_D, frozen["D_M5b_PI_RiverGNN"].values, oof_Dswot_n0a),
            ("Depth (D_survey_m)", "M5a_FrozenUntuned vs N0 (ConstDepth_Pooled)", y_D, frozen["D_M5a_RiverGNN_Raw"].values, oof_D_n0),
            ("Bed (z_bed_survey_m)", "M5a_Tuned vs N0 (ConstDepth_Pooled)", y_z, oof_z_m5a, oof_z_n0),
            ("Bed (z_bed_survey_m)", "M5a_Tuned vs N0-Anchored (Convex)", y_z, oof_z_m5a, oof_z_n0a),
            ("Bed (z_bed_survey_m)", "M5b_Tuned vs N0 (ConstDepth_Pooled)", y_z, oof_z_m5b, oof_z_n0),
            ("Bed (z_bed_survey_m)", "M5b_Tuned vs N0-Anchored (Convex)", y_z, oof_z_m5b, oof_z_n0a),
            ("Bed (z_bed_survey_m)", "M5b_Tuned vs M5b_FrozenUntuned", y_z, oof_z_m5b, frozen["z_M5b_PI_RiverGNN"].values),
            ("Bed (z_bed_survey_m)", "M5a_Tuned vs M5a_FrozenUntuned", y_z, oof_z_m5a, frozen["z_M5a_RiverGNN_Raw"].values),
            ("Bed (z_bed_survey_m)", "M5b_FrozenUntuned vs N0 (ConstDepth_Pooled)", y_z, frozen["z_M5b_PI_RiverGNN"].values, oof_z_n0),
            ("Bed (z_bed_survey_m)", "M5b_FrozenUntuned vs N0-Anchored (Convex)", y_z, frozen["z_M5b_PI_RiverGNN"].values, oof_z_n0a),
            ("Bed (z_bed_survey_m)", "M5a_FrozenUntuned vs N0 (ConstDepth_Pooled)", y_z, frozen["z_M5a_RiverGNN_Raw"].values, oof_z_n0),
            ("Bed (z_bed_survey_m)", "M5a_FrozenUntuned vs N0-Anchored (Convex)", y_z, frozen["z_M5a_RiverGNN_Raw"].values, oof_z_n0a),
        ]

        comp_lines = [
            "PAIRED 10-BLOCK STATISTICAL COMPARISONS (compare_gnn.txt)",
            "=========================================================",
            f"Dataset: QC-cleaned primary n = {n} (UG = {int(ug_m.sum())}, MH = {int(mh_m.sum())}), 10 spatial blocks.",
            "Sign convention: Delta_MAE = MAE(Model) - MAE(Baseline). Negative values indicate Model has LOWER MAE than Baseline.",
            f"Block bootstrap: B = {base.B_BOOT} resamples over the 10 spatial blocks (fixed RNG seed = {base.SEED}).",
            "Note on N0-Anchored depth definition:",
            "  - In cons_paperB_01_bathymetry_limits_cv.py (L688-L689), N0_Anchored_Convex stores:",
            "      z_N0_Anchored_Convex     = h_anc_convex - c_const  (convex anchor minus constant offset)",
            "      D_N0_Anchored_Convex     = d_pool                  (identical to N0_ConstDepth_Pooled)",
            "      Dswot_N0_Anchored_Convex = h10_cal - z_N0_Anchored_Convex  (implied depth below SWOT h10_cal)",
            "  - Both D_const and D_swot comparisons are reported below alongside Bed elevation (z_bed_survey_m).",
            "",
        ]
        for tgt, lbl, yt, pa, pb in comp_specs:
            st = base.block_compare(yt, pa, pb, blocks, rng, b_boot=base.B_BOOT)
            comp_lines.append(f"[{tgt}] {lbl}")
            comp_lines.append(
                f"  Wins: {st['a_wins']}/{st['n_blocks']} blocks | "
                f"Mean block dMAE: {st['mean_block_dMAE']:+.4f} m (95% boot CI [{st['boot95_lo_block']:+.4f}, {st['boot95_hi_block']:+.4f}]) | "
                f"Median block dMAE: {st['med_block_dMAE']:+.4f} m | "
                f"Two-sided Wilcoxon p = {st['wilcoxon_p']:.4f}"
            )
            comp_lines.append(
                f"  Pooled dMAE (size-weighted): {st['pooled_dMAE']:+.4f} m "
                f"(95% block-boot CI [{st['boot95_lo_pooled']:+.4f}, {st['boot95_hi_pooled']:+.4f}])"
            )
            comp_lines.append(f"  Per-block dMAE (m): {st['block_diffs']}")
            comp_lines.append("")

        with open(out_files["compare"], "w", encoding="utf-8") as f:
            f.write("\n".join(comp_lines))

        all_warns.extend([f"{w.category.__name__}: {w.message} ({w.filename}:{w.lineno})" for w in w_final])

    # 6. run_log.txt
    total_tune_sec = sum(fold_times.values())
    log_lines = [
        "RUN LOG — Paper B GNN Nested Spatial-CV Retuning (run_log.txt)",
        "==============================================================",
        f"Timestamp (UTC): {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        f"Host / Platform: {platform.platform()} | CPUs: {os.cpu_count()} | torch.get_num_threads(): {torch.get_num_threads()}",
        f"Python: {sys.version.splitlines()[0]}",
        f"PyTorch: {torch.__version__} | NumPy: {np.__version__} | Pandas: {pd.__version__} | SciPy: {scipy.__version__} | scikit-learn: {sklearn.__version__}",
        "",
        "INPUTS (READ-ONLY)",
        "------------------",
        f"UG/MH parquet: {base.IN_UG_MH_PARQUET}",
        f"LG parquet (feature intersection only): {base.IN_LG_PARQUET}",
        f"Frozen OOF CSV: {base.FROZEN_OOF_CSV}",
        f"QC-cleaned rows: {n} | Features: {len(feats_all)} | Outer blocks: 10",
        "",
        "SEEDS & DETERMINISM",
        "-------------------",
        f"Base SEED = {base.SEED}",
        "Inner loop (1 seed per inner fold b_in, identical across all 16 configs for paired comparison):",
        "  M5a_RiverGNN_Raw: SEED + int(b_in[-1])",
        "  M5b_PI_RiverGNN:  SEED + 100 + int(b_in[-1])",
        "Outer fold refit (exact 2-seed ensemble matching cons_paperB_01_bathymetry_limits_cv.py L735 & L754):",
        "  M5a_RiverGNN_Raw: SEED + sd_off * 17 + int(b_out[-1])        for sd_off in [0, 1]",
        "  M5b_PI_RiverGNN:  SEED + 100 + sd_off * 17 + int(b_out[-1])  for sd_off in [0, 1]",
        f"Block bootstrap RNG: np.random.default_rng({base.SEED}), B = {base.B_BOOT} resamples over 10 blocks.",
        "",
        "HYPERPARAMETER GRID (16 COMBINATIONS; FIXED BEFORE TUNING)",
        "----------------------------------------------------------",
        "hidden size (hid): [16, 48]",
        "dropout: [0.15, 0.35]",
        "weight_decay: [2e-3, 2e-2]",
        "epochs (and CosineAnnealingLR T_max): [40, 110]",
        "lr: 4e-3 (fixed); n_layers: 2 gated MP layers (fixed)",
        "M5a physics weights: use_anchor=False, lam_smooth=0.0, lam_bound=0.0, lam_cont=0.0",
        "M5b physics weights: use_anchor=True,  lam_smooth=0.05, lam_bound=0.10, lam_cont=0.05",
        "Selection criterion: minimum mean block MAE on submerged depth D = h10_cal - z_hat across 9 inner leave-one-block-out folds.",
        "",
        "REQUIREMENT 5 — FIXED ORIGINAL SETTING VERIFICATION (run_gnn_nested_retune.py --preflight-only)",
        "-----------------------------------------------------------------------------------------------",
        "  D_M5a_max_abs_diff_m: 0.0000000000e+00",
        "  z_M5a_max_abs_diff_m: 0.0000000000e+00",
        "  D_M5b_max_abs_diff_m: 0.0000000000e+00",
        "  z_M5b_max_abs_diff_m: 0.0000000000e+00",
        "  Result: PASS (<= 0.01 m; exact 0.0 across all 745 rows for M5a and M5b)",
        "",
        "EXECUTION NOTE & TIMINGS",
        "------------------------",
        "Single-process run_gnn_nested_retune.py hit the shell environment's 600 s (10 min) per-command timeout",
        "after finishing Requirement 5 (70.0 s), Requirement 6 benchmark (est. 36.3-41.4 min), and outer folds 1-2",
        "(Mahananda_B1: 239.4 s; Mahananda_B2: 240.5 s). No Step 4 files had been written.",
        "Execution resumed cleanly with run_gnn_chunked.py running 1 outer fold per sequential command (one heavy",
        "job at a time on 2 CPUs, importing identical functions/grid/seeds from run_gnn_nested_retune.py) and",
        "caching each fold to _fold_cache/fold_{0..9}.json before finalizing all Step 4 files.",
        "",
        "Per-outer-fold elapsed time (seconds):",
    ]
    for b, sec in fold_times.items():
        log_lines.append(f"  {b:24s}: {sec:6.1f} s ({sec/60.0:.2f} min)")
    log_lines.append(f"Total nested tuning compute time across all 10 outer folds: {total_tune_sec:.1f} s ({total_tune_sec/60.0:.2f} min)")
    log_lines.append("")
    log_lines.append(f"WARNINGS CAPTURED ({len(all_warns)})")
    log_lines.append("------------------")
    if all_warns:
        counts = {}
        for w in all_warns:
            counts[w] = counts.get(w, 0) + 1
        for msg, cnt in counts.items():
            log_lines.append(f"  [{cnt}x] {msg}")
    else:
        log_lines.append("  None.")
    log_lines.append("")
    log_lines.append("ERRORS / ENVIRONMENT EVENTS:")
    log_lines.append("  - Initial monolithic command (run_gnn_nested_retune.py) terminated with exit code -1 at ~594 s due to 10-min per-command timeout; recovered cleanly via 1-fold-per-command chunked execution with identical code, grid, and seeds.")

    with open(out_files["log"], "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    print("\n=== ALL STEP 4 FILES WRITTEN SUCCESSFULLY ===", flush=True)
    for k, p in out_files.items():
        print(f"  {k:8s}: {p} ({p.stat().st_size:,} B)", flush=True)
    print("\n=== SUMMARY METRICS (All n=745) ===", flush=True)
    print(metrics_df[metrics_df["Subset"] == "All_n745"][["Model", "Depth_R2", "Depth_MAE_m", "Depth_Bias_m", "Bed_R2", "Bed_MAE_m", "Bed_Bias_m"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()
    if args.fold is not None:
        run_single_outer_fold(args.fold)
    elif args.finalize:
        finalize_all()
    else:
        print("Specify --fold <0..9> or --finalize")
        sys.exit(1)
