"""
Standalone Nested Spatial-CV Retuning Script for Paper B PIRiverGNN (M5a & M5b).

Copied strictly from:
  /home/antigravity/swot_ganges_bathymetry/PaperB_RSE_Upgrade/05_RSE_Upgrade_Workspace/consolidated_baseline/scripts/cons_paperB_01_bathymetry_limits_cv.py
with ALL writes to old default paths removed. Writes ONLY into:
  /home/antigravity/swot_ganges_bathymetry/PaperB_GNN_retune/
and refuses to overwrite any existing file.
"""

import argparse
import hashlib
import os
import pathlib
import platform
import sys
import time
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.stats import wilcoxon, pearsonr
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# FIXED PATHS (READ-ONLY INPUTS; WRITE-ONLY TO PaperB_GNN_retune/)
# =============================================================================
ROOT = pathlib.Path("/home/antigravity/swot_ganges_bathymetry")
WS = ROOT / "PaperB_RSE_Upgrade" / "05_RSE_Upgrade_Workspace"
OUT_DIR = ROOT / "PaperB_GNN_retune"

IN_UG_MH_PARQUET = WS / "gate0c" / "glo30_repro" / "v2_ug_mh_multisensor_leakfree.parquet"
IN_LG_PARQUET = WS / "gate0c" / "glo30_repro" / "v2_lg_multisensor_leakfree.parquet"
FROZEN_OOF_CSV = WS / "consolidated_baseline" / "results" / "paperB_oof_noncircular_predictions.csv"

SEED = 2026
DELTA_SOB_FROM_EGM2008_M = -0.40
WSE_QC_TOL_M = 1.50
S2_WIDTH_FLOOR_M = 10.0
B_BOOT = 2000
MAX_HOURS_LIMIT = 6.0

torch.set_num_threads(2)

# Exact 42-feature candidate list from cons_paperB_01_bathymetry_limits_cv.py
SHIFT_INV_FEATS = [
    "node_p_width", "node_p_width_var", "node_sinuosity", "node_meand_len",
    "swot_wse_range", "swot_wse_u_p50", "swot_width_p10", "swot_width_p50",
    "swot_width_p90", "swot_width_range", "swot_dark_frac_p50",
    "swot_wse_p50_minus_p10", "swot_wse_p90_minus_p10", "swot_wse_p90_minus_p50",
    "s2_wet_width_med", "s2_wet_m10_med", "s2_wet_width_std", "s2_n_threads_med",
    "s2_char_width_med", "s2_char_frac_med", "s2_mndwi_p10", "s2_mndwi_p50",
    "s2_ndvi_p50", "s2_bright_p50",
    "s1_W_dry_med", "s1_W_monsoon_max", "s1_W_monsoon_p50", "s1_W_expand_mon_minus_dry",
    "s1_perm_channel_width", "s1_submerged_shelf_frac", "s1_inund_freq_mean",
    "s1_vv_dry_p50", "s1_vh_dry_p50", "s1_vv_mon_p50", "s1_vh_mon_p50", "sat_corridor_span_m",
    "glo30_bank_minus_p10", "glo30_incision_above_wsep10", "glo30_incision_above_wsep50",
    "glo30_bank_above_wsep90", "glo30_char_relief_m",
    "phys_log10_s2_width", "phys_s2_depth_prior", "phys_s2_area_prior",
    "phys_swot_s2_W_ratio", "phys_s1_s2_W_ratio",
    "g800_s2_width_mean", "g800_s1_mon_width_mean", "g800_glo30_incision_mean",
    "g3500_s2_width_mean", "g3500_s1_mon_width_mean", "g3500_glo30_incision_mean",
]

# Fixed 16-combination hyperparameter grid (includes original setting: hid=48, dropout=0.15, wd=2e-3, epochs=110)
GRID = [
    dict(config_id=idx + 1, hid=h, dropout=dr, weight_decay=wd, epochs=ep, lr=4e-3)
    for idx, (h, dr, wd, ep) in enumerate([
        (h, dr, wd, ep)
        for h in [16, 48]
        for dr in [0.15, 0.35]
        for wd in [2e-3, 2e-2]
        for ep in [40, 110]
    ])
]

ORIG_CFG = dict(hid=48, dropout=0.15, weight_decay=2e-3, epochs=110, lr=4e-3)


# =============================================================================
# DATA PREPARATION (EXACT COPY FROM cons_paperB_01_bathymetry_limits_cv.py)
# =============================================================================
def apply_survey_independent_geoid(df, delta_sob_from_egm2008=DELTA_SOB_FROM_EGM2008_M):
    d = df.copy()
    d["swot_wse_p10_cal"] = d["swot_wse_p10"] + delta_sob_from_egm2008
    d["swot_wse_p50_cal"] = d["swot_wse_p50"] + delta_sob_from_egm2008
    d["swot_wse_p90_cal"] = d["swot_wse_p90"] + delta_sob_from_egm2008
    d["swot_wse_p10_clean"] = d["swot_wse_p10_cal"]
    already_shifted = ("glo30_datum_shifted_to_sob" in d.columns) and bool(d["glo30_datum_shifted_to_sob"].fillna(False).all())
    if not already_shifted:
        for col in ["glo30_min_m", "glo30_p10_m", "glo30_p50_m", "glo30_p90_m", "glo30_bank_m"]:
            if col in d.columns:
                d[col] = d[col] + delta_sob_from_egm2008
        d["glo30_datum_shifted_to_sob"] = True
    return d


def add_derived_features(df):
    d = df.copy()
    d["swot_wse_p50_minus_p10"] = d["swot_wse_p50_cal"] - d["swot_wse_p10_clean"]
    d["swot_wse_p90_minus_p10"] = d["swot_wse_p90_cal"] - d["swot_wse_p10_clean"]
    d["swot_wse_p90_minus_p50"] = d["swot_wse_p90_cal"] - d["swot_wse_p50_cal"]
    d["glo30_bank_minus_p10"] = d["glo30_bank_m"] - d["glo30_p10_m"]
    d["glo30_incision_above_wsep10"] = d["glo30_bank_m"] - d["swot_wse_p10_clean"]
    d["glo30_incision_above_wsep50"] = d["glo30_bank_m"] - d["swot_wse_p50_cal"]
    d["glo30_bank_above_wsep90"] = d["glo30_bank_m"] - d["swot_wse_p90_cal"]
    d["glo30_char_relief_m"] = d["glo30_p50_m"] - d["glo30_p10_m"]
    w_s2 = np.maximum(S2_WIDTH_FLOOR_M, d["s2_wet_width_med"].fillna(d["node_p_width"]).values)
    d["phys_log10_s2_width"] = np.log10(w_s2)
    d["phys_s2_depth_prior"] = 0.28 * (w_s2 ** 0.35)
    d["phys_s2_area_prior"] = w_s2 * d["phys_s2_depth_prior"]
    d["phys_swot_s2_W_ratio"] = d["swot_width_p10"] / w_s2
    d["phys_s1_s2_W_ratio"] = d["s1_W_monsoon_max"] / w_s2

    rcol = "river" if "river" in d.columns else None
    groups = d.groupby(rcol) if rcol else [("LG", d)]
    for col_out in ["g800_s2_width_mean", "g800_s1_mon_width_mean", "g800_glo30_incision_mean",
                    "g3500_s2_width_mean", "g3500_s1_mon_width_mean", "g3500_glo30_incision_mean"]:
        d[col_out] = np.nan
    for _, g in groups:
        idx = g.index.values
        dist = g["node_dist_out"].values
        s2v = np.maximum(S2_WIDTH_FLOOR_M, g["s2_wet_width_med"].fillna(g["node_p_width"]).values)
        s1v = g["s1_W_monsoon_max"].fillna(pd.Series(s2v, index=g.index)).values
        incv = g["glo30_incision_above_wsep10"].fillna(0.0).values
        D = np.abs(dist[:, None] - dist[None, :])
        for rad, pref in [(800.0, "g800"), (3500.0, "g3500")]:
            W = (D <= rad).astype(float)
            W /= np.maximum(1.0, W.sum(axis=1, keepdims=True))
            d.loc[idx, f"{pref}_s2_width_mean"] = W @ s2v
            d.loc[idx, f"{pref}_s1_mon_width_mean"] = W @ s1v
            d.loc[idx, f"{pref}_glo30_incision_mean"] = W @ incv
    return d


def apply_monotonic_wse_qc(df, tol_m=WSE_QC_TOL_M):
    d = df.copy()
    d["iso_wse_sv"] = np.nan
    d["iso_wse_swot"] = np.nan
    d["qc_sv_resid_m"] = np.nan
    d["qc_swot_resid_m"] = np.nan
    d["qc_pass_sv"] = False
    d["qc_pass_swot"] = False
    d["qc_pass_both"] = False
    for _, g0 in d.groupby("river"):
        g = g0.sort_values("node_dist_out").copy()
        x = g["node_dist_out"].values
        sv_med = g["wse_survey_est_m"].rolling(15, center=True, min_periods=3).median().values
        sw_med = g["swot_wse_p10_clean"].rolling(15, center=True, min_periods=3).median().values
        iso_sv = IsotonicRegression(increasing=True).fit_transform(x, sv_med)
        iso_sw = IsotonicRegression(increasing=True).fit_transform(x, sw_med)
        r_sv = g["wse_survey_est_m"].values - iso_sv
        r_sw = g["swot_wse_p10_clean"].values - iso_sw
        p_sv = np.abs(r_sv) <= tol_m
        p_sw = np.abs(r_sw) <= tol_m
        idx = g.index.values
        d.loc[idx, "iso_wse_sv"] = iso_sv
        d.loc[idx, "iso_wse_swot"] = iso_sw
        d.loc[idx, "qc_sv_resid_m"] = r_sv
        d.loc[idx, "qc_swot_resid_m"] = r_sw
        d.loc[idx, "qc_pass_sv"] = p_sv
        d.loc[idx, "qc_pass_swot"] = p_sw
        d.loc[idx, "qc_pass_both"] = p_sv & p_sw
    return d


def get_H(d):
    base = d["swot_wse_p10_clean"].fillna(d["swot_wse_p10_clean"].median()).values
    c1 = d["swot_wse_p50_cal"].fillna(pd.Series(base, index=d.index)).values
    c2 = d["glo30_p10_m"].fillna(pd.Series(base, index=d.index)).values
    c3 = d["glo30_bank_m"].fillna(pd.Series(base, index=d.index)).values
    return np.column_stack([base, c1, c2, c3]).astype(np.float32)


def fit_convex_n0_anchor(H_tr, y_z_tr, d_const):
    def huber(r, delta=1.5):
        ar = np.abs(r)
        return np.mean(np.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta)))

    def obj(params):
        logits = params[:H_tr.shape[1]]
        c_off = params[-1]
        e = np.exp(logits - np.max(logits))
        w = e / np.sum(e)
        pred = H_tr @ w - c_off
        return huber(pred - y_z_tr, delta=1.5)

    p0 = np.zeros(H_tr.shape[1] + 1)
    p0[-1] = d_const
    res = minimize(obj, p0, method="BFGS")
    logits = res.x[:H_tr.shape[1]]
    e = np.exp(logits - np.max(logits))
    return e / np.sum(e), float(res.x[-1])


# =============================================================================
# GRAPH BUILDER & PIRiverGNN (EXACT ARCHITECTURE; PARAMETERIZED HYPERPARAMETERS)
# =============================================================================
def build_directed_adj(dist, rivers):
    dist = np.asarray(dist, dtype=np.float64)
    riv = np.asarray(rivers)
    same_riv = (riv[:, None] == riv[None, :])
    dd = dist[None, :] - dist[:, None]
    ad = np.abs(dd)
    valid = same_riv & (ad > 0.0)
    w_s = np.where(valid & (ad <= 800.0), np.exp(-ad / 400.0), 0.0).astype(np.float32)
    w_l = np.where(valid & (ad <= 3500.0), np.exp(-ad / 1750.0), 0.0).astype(np.float32)
    A_up_s = np.where(dd > 0.0, w_s, 0.0).astype(np.float32)
    A_dn_s = np.where(dd < 0.0, w_s, 0.0).astype(np.float32)
    A_up_l = np.where(dd > 0.0, w_l, 0.0).astype(np.float32)
    A_dn_l = np.where(dd < 0.0, w_l, 0.0).astype(np.float32)
    for A in (A_up_s, A_dn_s, A_up_l, A_dn_l):
        rs = A.sum(axis=1, keepdims=True)
        np.divide(A, np.maximum(1e-6, rs), out=A)
    return A_up_s, A_dn_s, A_up_l, A_dn_l


class PIRiverGNN(nn.Module):
    def __init__(self, in_dim, hid=48, dropout=0.15, use_anchor=True):
        super().__init__()
        self.use_anchor = use_anchor
        self.in_proj = nn.Linear(in_dim, hid)
        self.msg_up_s = nn.Linear(hid, hid)
        self.msg_dn_s = nn.Linear(hid, hid)
        self.msg_up_l = nn.Linear(hid, hid)
        self.msg_dn_l = nn.Linear(hid, hid)
        self.upd1 = nn.Linear(hid * 5, hid)
        self.gate1 = nn.Linear(hid * 5, hid)
        self.upd2 = nn.Linear(hid * 5, hid)
        self.gate2 = nn.Linear(hid * 5, hid)
        self.ln1 = nn.LayerNorm(hid)
        self.ln2 = nn.LayerNorm(hid)
        self.drop = nn.Dropout(dropout)
        self.anchor_logits = nn.Parameter(torch.zeros(4))
        self.head_depth = nn.Sequential(nn.Linear(hid, hid // 2), nn.SiLU(), nn.Linear(hid // 2, 1))
        self.head_raw_z = nn.Sequential(nn.Linear(hid, hid // 2), nn.SiLU(), nn.Linear(hid // 2, 1))
        self.head_logA = nn.Sequential(nn.Linear(hid, hid // 2), nn.SiLU(), nn.Linear(hid // 2, 1))

    def mp_layer(self, h, A_us, A_ds, A_ul, A_dl, upd, gate, ln):
        m = torch.cat([
            h,
            A_us @ self.msg_up_s(h),
            A_ds @ self.msg_dn_s(h),
            A_ul @ self.msg_up_l(h),
            A_dl @ self.msg_dn_l(h),
        ], dim=-1)
        g = torch.sigmoid(gate(m))
        return ln(h + g * F.silu(upd(self.drop(m))))

    def forward(self, X, H_sat, logA_prior, A_us, A_ds, A_ul, A_dl):
        h = F.silu(self.in_proj(X))
        h = self.mp_layer(h, A_us, A_ds, A_ul, A_dl, self.upd1, self.gate1, self.ln1)
        h = self.mp_layer(h, A_us, A_ds, A_ul, A_dl, self.upd2, self.gate2, self.ln2)
        if self.use_anchor:
            w = torch.softmax(self.anchor_logits, dim=0)
            anchor = (H_sat * w[None, :]).sum(dim=1)
            d_eff = F.softplus(self.head_depth(h).squeeze(-1)) + 0.15
            z_hat = anchor - d_eff
        else:
            anchor = H_sat[:, 0]
            z_hat = self.head_raw_z(h).squeeze(-1)
            d_eff = anchor - z_hat
        logA_hat = logA_prior + self.head_logA(h).squeeze(-1)
        return z_hat, d_eff, logA_hat, anchor


def prepare_split_tensors(X_tr, H_tr, lAp_tr, yz_tr, ylA_tr, dist_tr, riv_tr, w_s2_tr,
                          X_te, H_te, lAp_te, dist_te, riv_te):
    """
    Strictly inductive per-split feature scaling and graph construction:
    mu/sd and training graph are computed ONLY from (X_tr, dist_tr, riv_tr);
    evaluation graph is computed ONLY from (dist_te, riv_te).
    Mathematically identical to train_gnn_fold in cons_paperB_01_bathymetry_limits_cv.py.
    """
    mu = np.nanmean(X_tr, axis=0)
    sd = np.nanstd(X_tr, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xtr_n = np.clip(np.nan_to_num((X_tr - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)
    Xte_n = np.clip(np.nan_to_num((X_te - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)

    Aus_tr, Ads_tr, Aul_tr, Adl_tr = [torch.tensor(a) for a in build_directed_adj(dist_tr, riv_tr)]
    Aus_te, Ads_te, Aul_te, Adl_te = [torch.tensor(a) for a in build_directed_adj(dist_te, riv_te)]

    d_arr = np.asarray(dist_tr, dtype=np.float64)
    r_arr = np.asarray(riv_tr)
    ad_mat = np.abs(d_arr[:, None] - d_arr[None, :])
    em = np.triu((r_arr[:, None] == r_arr[None, :]) & (ad_mat >= 100.0) & (ad_mat <= 1000.0), k=1)
    edge_i, edge_j = np.where(em)

    return dict(
        in_dim=Xtr_n.shape[1],
        Xtr_t=torch.tensor(Xtr_n),
        Xte_t=torch.tensor(Xte_n),
        Htr_t=torch.tensor(H_tr.astype(np.float32)),
        Hte_t=torch.tensor(H_te.astype(np.float32)),
        lAp_tr_t=torch.tensor(lAp_tr.astype(np.float32)),
        lAp_te_t=torch.tensor(lAp_te.astype(np.float32)),
        yz_t=torch.tensor(yz_tr.astype(np.float32)),
        ylA_t=torch.tensor(ylA_tr.astype(np.float32)),
        ws2_t=torch.tensor(np.maximum(S2_WIDTH_FLOOR_M, w_s2_tr).astype(np.float32)),
        Aus_tr=Aus_tr, Ads_tr=Ads_tr, Aul_tr=Aul_tr, Adl_tr=Adl_tr,
        Aus_te=Aus_te, Ads_te=Ads_te, Aul_te=Aul_te, Adl_te=Adl_te,
        ei_t=torch.tensor(edge_i, dtype=torch.long),
        ej_t=torch.tensor(edge_j, dtype=torch.long),
        n_edges=len(edge_i),
    )


def fit_gnn_from_tensors(pack, use_anchor, lam_smooth, lam_bound, lam_cont,
                         hid, dropout, weight_decay, epochs, lr, seed):
    torch.manual_seed(seed)
    model = PIRiverGNN(pack["in_dim"], hid=hid, dropout=dropout, use_anchor=use_anchor)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xtr_t, Htr_t, lAp_tr_t = pack["Xtr_t"], pack["Htr_t"], pack["lAp_tr_t"]
    yz_t, ylA_t, ws2_t = pack["yz_t"], pack["ylA_t"], pack["ws2_t"]
    Aus_tr, Ads_tr, Aul_tr, Adl_tr = pack["Aus_tr"], pack["Ads_tr"], pack["Aul_tr"], pack["Adl_tr"]
    ei_t, ej_t, n_edges = pack["ei_t"], pack["ej_t"], pack["n_edges"]

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        z_h, d_h, lA_h, _ = model(Xtr_t, Htr_t, lAp_tr_t, Aus_tr, Ads_tr, Aul_tr, Adl_tr)
        loss = F.huber_loss(z_h, yz_t, delta=1.5) + 0.5 * F.huber_loss(lA_h, ylA_t, delta=0.25)
        if lam_smooth > 0 and n_edges > 0:
            loss = loss + lam_smooth * F.huber_loss(d_h[ei_t], d_h[ej_t], delta=1.0)
        if lam_bound > 0:
            loss = loss + lam_bound * torch.mean(F.relu(z_h - (Htr_t[:, 0] - 0.1)) ** 2)
        if lam_cont > 0:
            d_pos = torch.clamp(Htr_t[:, 0] - z_h, min=0.25)
            lA_phys = torch.log10(ws2_t * d_pos)
            loss = loss + lam_cont * F.huber_loss(lA_h, lA_phys, delta=0.25)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        z_te, d_te, lA_te, anc_te = model(
            pack["Xte_t"], pack["Hte_t"], pack["lAp_te_t"],
            pack["Aus_te"], pack["Ads_te"], pack["Aul_te"], pack["Adl_te"]
        )
        anchor_w = torch.softmax(model.anchor_logits, dim=0).numpy() if use_anchor else None
    return z_te.numpy(), d_te.numpy(), lA_te.numpy(), anc_te.numpy(), anchor_w


# =============================================================================
# EVALUATION & STATISTICAL COMPARISON HELPERS
# =============================================================================
def eval_metrics(y_true, y_pred):
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    r = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-9 else 0.0
    return dict(R2=r2, MAE=mae, RMSE=rmse, Bias=bias, r=r)


def block_compare(y_true, pred_a, pred_b, blocks, rng, b_boot=B_BOOT):
    """
    Paired comparison of Model A minus Baseline B across spatial blocks.
    Negative delta MAE means Model A beats Baseline B (lower MAE).
    Returns block-mean delta MAE, block-median delta MAE, pooled delta MAE,
    block-bootstrap 95% CI (2000 resamples over blocks), wins/10, and two-sided Wilcoxon p.
    """
    uniq_b = sorted(np.unique(blocks))
    d_list = []
    ae_a_blocks = []
    ae_b_blocks = []
    for b in uniq_b:
        m = (blocks == b)
        ae_a = np.abs(y_true[m] - pred_a[m])
        ae_b = np.abs(y_true[m] - pred_b[m])
        ae_a_blocks.append(ae_a)
        ae_b_blocks.append(ae_b)
        d_list.append(float(np.mean(ae_a) - np.mean(ae_b)))
    d = np.array(d_list, dtype=float)
    n_b = len(d)
    p_val = float(wilcoxon(d, alternative="two-sided").pvalue) if np.any(d != 0) else 1.0

    # Block bootstrap (2000 resamples over blocks) — unweighted mean of block MAE diffs (matches Table S3)
    idx = rng.integers(0, n_b, size=(b_boot, n_b))
    bm_unw = d[idx].mean(axis=1)
    lo_unw, hi_unw = np.percentile(bm_unw, [2.5, 97.5])

    # Also compute pooled (size-weighted) MAE diff and its block-bootstrap 95% CI
    sum_a = np.array([float(x.sum()) for x in ae_a_blocks])
    sum_b = np.array([float(x.sum()) for x in ae_b_blocks])
    cnt_b = np.array([len(x) for x in ae_a_blocks], dtype=float)
    pooled_diff = float(np.mean(np.abs(y_true - pred_a)) - np.mean(np.abs(y_true - pred_b)))
    bm_pool = (sum_a[idx].sum(axis=1) - sum_b[idx].sum(axis=1)) / cnt_b[idx].sum(axis=1)
    lo_pool, hi_pool = np.percentile(bm_pool, [2.5, 97.5])

    return dict(
        n_blocks=n_b,
        a_wins=int(np.sum(d < 0)),
        mean_block_dMAE=float(np.mean(d)),
        med_block_dMAE=float(np.median(d)),
        boot95_lo_block=float(lo_unw),
        boot95_hi_block=float(hi_unw),
        pooled_dMAE=pooled_diff,
        boot95_lo_pooled=float(lo_pool),
        boot95_hi_pooled=float(hi_pool),
        wilcoxon_p=p_val,
        block_diffs={b: round(float(v), 5) for b, v in zip(uniq_b, d)},
    )


def load_qc_dataset():
    df_tr_raw0 = pd.read_parquet(IN_UG_MH_PARQUET)
    df_lg_raw0 = pd.read_parquet(IN_LG_PARQUET)
    df_tr_raw = add_derived_features(apply_survey_independent_geoid(df_tr_raw0, DELTA_SOB_FROM_EGM2008_M))
    df_lg_all = add_derived_features(apply_survey_independent_geoid(df_lg_raw0, DELTA_SOB_FROM_EGM2008_M))

    for d in (df_tr_raw, df_lg_all):
        d["D_survey_m"] = d["sv_d_mean_m"].astype(float)
        d["z_bed_survey_m"] = (d["wse_survey_est_m"] - d["sv_d_mean_m"]).astype(float)
        d["A_survey_m2"] = np.maximum(1.0, d["sv_area_m2"].astype(float))
        d["log10_A_survey"] = np.log10(d["A_survey_m2"])

    df_lg = df_lg_all[
        df_lg_all["swot_wse_p10_clean"].between(0.0, 12.0)
        & df_lg_all["s2_wet_width_med"].notna()
        & df_lg_all["z_bed_wet_m"].notna()
    ].reset_index(drop=True)

    df_tr_tagged = apply_monotonic_wse_qc(df_tr_raw, tol_m=WSE_QC_TOL_M)
    df_tr = df_tr_tagged[df_tr_tagged["qc_pass_both"]].reset_index(drop=True)
    feats_all = [c for c in SHIFT_INV_FEATS if c in df_tr.columns and c in df_lg.columns]
    return df_tr, feats_all


def run_original_check(df_tr, feats_all):
    """Requirement 5: verify our standalone code reproduces frozen M5a and M5b within 0.01 m."""
    frozen = pd.read_csv(FROZEN_OOF_CSV)
    assert list(df_tr["xs_uid"]) == list(frozen["xs_uid"]), "xs_uid alignment mismatch vs frozen OOF!"
    assert len(df_tr) == 745, f"Expected 745 rows, got {len(df_tr)}"

    X_all = df_tr[feats_all].values
    H_all = get_H(df_tr)
    w_s2_all = np.maximum(S2_WIDTH_FLOOR_M, df_tr["s2_wet_width_med"].fillna(df_tr["node_p_width"]).values)
    lAp_all = np.log10(w_s2_all * 0.28 * (w_s2_all ** 0.35))
    y_z = df_tr["z_bed_survey_m"].values
    y_lA = df_tr["log10_A_survey"].values
    h10 = df_tr["swot_wse_p10_clean"].values
    blocks = df_tr["spatial_block"].values
    uniq_blocks = sorted(np.unique(blocks))
    rivers = df_tr["river"].values
    dists = df_tr["node_dist_out"].values

    z5a_oof = np.zeros(len(df_tr))
    z5b_oof = np.zeros(len(df_tr))
    for b in uniq_blocks:
        te = (blocks == b)
        tr = ~te
        pack = prepare_split_tensors(
            X_all[tr], H_all[tr], lAp_all[tr], y_z[tr], y_lA[tr], dists[tr], rivers[tr], w_s2_all[tr],
            X_all[te], H_all[te], lAp_all[te], dists[te], rivers[te]
        )
        z5a_l = []
        for sd_off in [0, 1]:
            zp, _, _, _, _ = fit_gnn_from_tensors(
                pack, use_anchor=False, lam_smooth=0.0, lam_bound=0.0, lam_cont=0.0,
                **ORIG_CFG, seed=SEED + sd_off * 17 + int(b[-1])
            )
            z5a_l.append(zp)
        z5a_oof[te] = np.mean(z5a_l, axis=0)

        z5b_l = []
        for sd_off in [0, 1]:
            zp, _, _, _, _ = fit_gnn_from_tensors(
                pack, use_anchor=True, lam_smooth=0.05, lam_bound=0.10, lam_cont=0.05,
                **ORIG_CFG, seed=SEED + 100 + sd_off * 17 + int(b[-1])
            )
            z5b_l.append(zp)
        z5b_oof[te] = np.mean(z5b_l, axis=0)

    d5a_oof = h10 - z5a_oof
    d5b_oof = h10 - z5b_oof

    diffs = {
        "D_M5a_max_abs_diff_m": float(np.max(np.abs(d5a_oof - frozen["D_M5a_RiverGNN_Raw"].values))),
        "z_M5a_max_abs_diff_m": float(np.max(np.abs(z5a_oof - frozen["z_M5a_RiverGNN_Raw"].values))),
        "D_M5b_max_abs_diff_m": float(np.max(np.abs(d5b_oof - frozen["D_M5b_PI_RiverGNN"].values))),
        "z_M5b_max_abs_diff_m": float(np.max(np.abs(z5b_oof - frozen["z_M5b_PI_RiverGNN"].values))),
    }
    return diffs


def benchmark_single_fits(df_tr, feats_all):
    """Requirement 6: Time single inner fits across (hid, epochs) tiers to estimate total runtime."""
    X_all = df_tr[feats_all].values
    H_all = get_H(df_tr)
    w_s2_all = np.maximum(S2_WIDTH_FLOOR_M, df_tr["s2_wet_width_med"].fillna(df_tr["node_p_width"]).values)
    lAp_all = np.log10(w_s2_all * 0.28 * (w_s2_all ** 0.35))
    y_z = df_tr["z_bed_survey_m"].values
    y_lA = df_tr["log10_A_survey"].values
    blocks = df_tr["spatial_block"].values
    uniq_blocks = sorted(np.unique(blocks))
    rivers = df_tr["river"].values
    dists = df_tr["node_dist_out"].values

    b_out, b_in = uniq_blocks[0], uniq_blocks[1]
    in_tr = (blocks != b_out) & (blocks != b_in)
    in_val = (blocks == b_in)

    t0_prep = time.perf_counter()
    pack = prepare_split_tensors(
        X_all[in_tr], H_all[in_tr], lAp_all[in_tr], y_z[in_tr], y_lA[in_tr],
        dists[in_tr], rivers[in_tr], w_s2_all[in_tr],
        X_all[in_val], H_all[in_val], lAp_all[in_val], dists[in_val], rivers[in_val]
    )
    t_prep = time.perf_counter() - t0_prep

    timings = {}
    for m_label, use_anc, ls, lb, lc in [
        ("M5a", False, 0.0, 0.0, 0.0),
        ("M5b", True, 0.05, 0.10, 0.05),
    ]:
        for hid in [16, 48]:
            for ep in [40, 110]:
                t0 = time.perf_counter()
                fit_gnn_from_tensors(
                    pack, use_anchor=use_anc, lam_smooth=ls, lam_bound=lb, lam_cont=lc,
                    hid=hid, dropout=0.15, weight_decay=2e-3, epochs=ep, lr=4e-3, seed=SEED + 1
                )
                dt = time.perf_counter() - t0
                timings[(m_label, hid, ep)] = dt

    # 90 inner splits (10 outer x 9 inner) x 4 configs per (hid, ep) pair per model + 40 outer refits
    est_inner_sec = 0.0
    for m_label in ["M5a", "M5b"]:
        for hid in [16, 48]:
            for ep in [40, 110]:
                # 4 combinations of (dropout x weight_decay) per (hid, ep), across 90 inner folds
                est_inner_sec += 90 * 4 * timings[(m_label, hid, ep)]
    est_prep_sec = (90 + 10) * t_prep
    est_outer_sec = 20 * timings[("M5a", 48, 110)] + 20 * timings[("M5b", 48, 110)]
    est_total_sec = est_prep_sec + est_inner_sec + est_outer_sec
    return t_prep, timings, est_total_sec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true",
                        help="Only run Requirement 5 verification and Requirement 6 timing benchmark.")
    args = parser.parse_args()

    t_start_all = time.perf_counter()
    captured_warnings = []

    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")

        # Refuse to overwrite any existing Step 4 outputs before doing heavy work
        out_files = {
            "tuning": OUT_DIR / "tuning_gnn.csv",
            "chosen": OUT_DIR / "chosen_settings_gnn.csv",
            "pred": OUT_DIR / "pred_gnn_tuned.csv",
            "metrics": OUT_DIR / "metrics_gnn.csv",
            "compare": OUT_DIR / "compare_gnn.txt",
            "log": OUT_DIR / "run_log.txt",
        }
        if not args.preflight_only:
            existing = [str(p) for p in out_files.values() if p.exists()]
            if existing:
                print("STOP: Refusing to overwrite existing output file(s):", existing, flush=True)
                sys.exit(1)

        print("Loading QC-cleaned n=745 dataset...", flush=True)
        df_tr, feats_all = load_qc_dataset()
        print(f"Loaded df_tr shape={df_tr.shape}, n_features={len(feats_all)}", flush=True)

        # ---- REQUIREMENT 5: FIXED-SETTING REPRODUCTION CHECK (M5a & M5b) ----
        print("\n=== REQUIREMENT 5: FIXED ORIGINAL SETTING SANITY CHECK ===", flush=True)
        t0_chk = time.perf_counter()
        diffs = run_original_check(df_tr, feats_all)
        t_chk = time.perf_counter() - t0_chk
        for k, v in diffs.items():
            print(f"  {k}: {v:.10e}", flush=True)
        max_err = max(diffs.values())
        print(f"  Check elapsed: {t_chk:.2f} s | Max diff across M5a & M5b (depth & bed): {max_err:.10e} m", flush=True)
        if max_err > 0.01:
            print("STOP: Standalone code FAILED Requirement 5 (diff > 0.01 m). Aborting.", flush=True)
            sys.exit(2)
        print("  REQUIREMENT 5 PASS (<= 0.01 m).", flush=True)

        # ---- REQUIREMENT 6: TIMING BENCHMARK ----
        print("\n=== REQUIREMENT 6: SINGLE-FIT TIMING BENCHMARK ===", flush=True)
        t_prep, timings, est_total_sec = benchmark_single_fits(df_tr, feats_all)
        print(f"  One split tensor/graph prep time: {t_prep:.4f} s", flush=True)
        for (ml, hid, ep), dt in sorted(timings.items()):
            print(f"  Single fit {ml} (hid={hid:2d}, epochs={ep:3d}): {dt:.4f} s", flush=True)
        est_min = est_total_sec / 60.0
        est_hr = est_total_sec / 3600.0
        print(f"  Estimated total run time (2,880 inner + 40 outer fits): {est_total_sec:.1f} s ({est_min:.2f} min / {est_hr:.3f} hr)", flush=True)

        if est_hr > MAX_HOURS_LIMIT:
            print(f"STOP: Estimated runtime {est_hr:.2f} hr exceeds {MAX_HOURS_LIMIT:.1f} hr limit. Stopping to ask user.", flush=True)
            sys.exit(3)

        if args.preflight_only:
            print("\nPreflight complete (--preflight-only). Ready to run full nested tuning.", flush=True)
            return

        # ---- STEP 3: FULL NESTED 10-BLOCK SPATIAL CV TUNING ----
        print("\n=== STEP 3: NESTED 10-BLOCK SPATIAL CV TUNING (16 CONFIGS x M5a & M5b) ===", flush=True)
        t0_tune = time.perf_counter()

        X_all = df_tr[feats_all].values
        H_all = get_H(df_tr)
        w_s2_all = np.maximum(S2_WIDTH_FLOOR_M, df_tr["s2_wet_width_med"].fillna(df_tr["node_p_width"]).values)
        lAp_all = np.log10(w_s2_all * 0.28 * (w_s2_all ** 0.35))
        y_z = df_tr["z_bed_survey_m"].values
        y_D = df_tr["D_survey_m"].values
        y_lA = df_tr["log10_A_survey"].values
        h10 = df_tr["swot_wse_p10_clean"].values
        blocks = df_tr["spatial_block"].values
        uniq_blocks = sorted(np.unique(blocks))
        rivers = df_tr["river"].values
        dists = df_tr["node_dist_out"].values

        model_specs = [
            ("M5a_RiverGNN_Raw", False, 0.0, 0.0, 0.0, 0),
            ("M5b_PI_RiverGNN", True, 0.05, 0.10, 0.05, 100),
        ]

        tuning_rows = []
        chosen_rows = []

        oof_z_tuned = {ms[0]: np.zeros(len(df_tr)) for ms in model_specs}
        oof_D_tuned = {ms[0]: np.zeros(len(df_tr)) for ms in model_specs}
        oof_h_anc_m5b = np.zeros(len(df_tr))
        oof_d_inc_m5b = np.zeros(len(df_tr))

        # Also compute N0_ConstDepth_Pooled and N0_Anchored_Convex on exact same outer folds
        oof_D_n0 = np.zeros(len(df_tr))
        oof_z_n0 = np.zeros(len(df_tr))
        oof_D_n0a = np.zeros(len(df_tr))
        oof_Dswot_n0a = np.zeros(len(df_tr))
        oof_z_n0a = np.zeros(len(df_tr))
        oof_h_anc_n0a = np.zeros(len(df_tr))

        for outer_idx, b_out in enumerate(uniq_blocks):
            t0_b = time.perf_counter()
            te_out = (blocks == b_out)
            tr_out = ~te_out
            inner_blocks = [bb for bb in uniq_blocks if bb != b_out]

            # Baselines on outer fold (exact cons_paperB_01 formulas)
            d_pool = float(np.mean(y_D[tr_out]))
            oof_D_n0[te_out] = d_pool
            oof_z_n0[te_out] = h10[te_out] - d_pool

            w_n0, c_n0 = fit_convex_n0_anchor(H_all[tr_out], y_z[tr_out], d_pool)
            h_anc_te = H_all[te_out] @ w_n0
            oof_h_anc_n0a[te_out] = h_anc_te
            oof_z_n0a[te_out] = h_anc_te - c_n0
            oof_D_n0a[te_out] = d_pool
            oof_Dswot_n0a[te_out] = h10[te_out] - oof_z_n0a[te_out]

            # Precompute strictly isolated inner-loop tensors (held-out b_out completely excluded!)
            inner_packs = {}
            for b_in in inner_blocks:
                in_val = (blocks == b_in)
                in_tr = tr_out & (~in_val)
                # Explicit assertion: ZERO overlap with held-out outer block b_out
                assert not np.any(in_tr & te_out) and not np.any(in_val & te_out)
                inner_packs[b_in] = (
                    in_val,
                    prepare_split_tensors(
                        X_all[in_tr], H_all[in_tr], lAp_all[in_tr], y_z[in_tr], y_lA[in_tr],
                        dists[in_tr], rivers[in_tr], w_s2_all[in_tr],
                        X_all[in_val], H_all[in_val], lAp_all[in_val], dists[in_val], rivers[in_val]
                    )
                )

            # Precompute outer-fold refit tensors (held-out b_out strictly only in test graph)
            outer_pack = prepare_split_tensors(
                X_all[tr_out], H_all[tr_out], lAp_all[tr_out], y_z[tr_out], y_lA[tr_out],
                dists[tr_out], rivers[tr_out], w_s2_all[tr_out],
                X_all[te_out], H_all[te_out], lAp_all[te_out], dists[te_out], rivers[te_out]
            )

            for m_name, use_anc, ls, lb, lc, seed_base in model_specs:
                best_score = float("inf")
                best_cfg = None
                orig_score = None

                for cfg in GRID:
                    block_maes_d = []
                    block_maes_z = []
                    for b_in in inner_blocks:
                        in_val, pack = inner_packs[b_in]
                        seed_in = SEED + seed_base + int(b_in[-1])
                        z_val, _, _, _, _ = fit_gnn_from_tensors(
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
                        cfg["hid"] == ORIG_CFG["hid"]
                        and cfg["dropout"] == ORIG_CFG["dropout"]
                        and cfg["weight_decay"] == ORIG_CFG["weight_decay"]
                        and cfg["epochs"] == ORIG_CFG["epochs"]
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
                        best_cfg["hid"] == ORIG_CFG["hid"]
                        and best_cfg["dropout"] == ORIG_CFG["dropout"]
                        and best_cfg["weight_decay"] == ORIG_CFG["weight_decay"]
                        and best_cfg["epochs"] == ORIG_CFG["epochs"]
                    ),
                    best_inner_mean_block_depth_MAE_m=round(best_score, 6),
                    orig_inner_mean_block_depth_MAE_m=round(orig_score, 6),
                    inner_gain_vs_orig_m=round(best_score - orig_score, 6),
                ))

                # Outer refit with exact 2-seed ensemble and seed formula from cons_paperB_01
                z_ens, d_inc_ens, anc_ens = [], [], []
                for sd_off in [0, 1]:
                    seed_out = SEED + seed_base + sd_off * 17 + int(b_out[-1])
                    zp, dp, _, ancp, _ = fit_gnn_from_tensors(
                        outer_pack, use_anchor=use_anc, lam_smooth=ls, lam_bound=lb, lam_cont=lc,
                        hid=best_cfg["hid"], dropout=best_cfg["dropout"],
                        weight_decay=best_cfg["weight_decay"], epochs=best_cfg["epochs"],
                        lr=best_cfg["lr"], seed=seed_out
                    )
                    z_ens.append(zp)
                    d_inc_ens.append(dp)
                    anc_ens.append(ancp)
                z_pred = np.mean(z_ens, axis=0)
                oof_z_tuned[m_name][te_out] = z_pred
                oof_D_tuned[m_name][te_out] = h10[te_out] - z_pred
                if m_name == "M5b_PI_RiverGNN":
                    oof_d_inc_m5b[te_out] = np.mean(d_inc_ens, axis=0)
                    oof_h_anc_m5b[te_out] = np.mean(anc_ens, axis=0)

            dt_b = time.perf_counter() - t0_b
            print(
                f"  Outer fold {outer_idx+1:2d}/10 ({b_out:22s}) done in {dt_b:5.1f}s | "
                f"M5a chosen: h={chosen_rows[-2]['hid']} dr={chosen_rows[-2]['dropout']} wd={chosen_rows[-2]['weight_decay']} ep={chosen_rows[-2]['epochs']} (inMAE={chosen_rows[-2]['best_inner_mean_block_depth_MAE_m']:.4f}) | "
                f"M5b chosen: h={chosen_rows[-1]['hid']} dr={chosen_rows[-1]['dropout']} wd={chosen_rows[-1]['weight_decay']} ep={chosen_rows[-1]['epochs']} (inMAE={chosen_rows[-1]['best_inner_mean_block_depth_MAE_m']:.4f})",
                flush=True
            )

        t_tune = time.perf_counter() - t0_tune
        print(f"\nNested tuning completed in {t_tune:.1f} s ({t_tune/60.0:.2f} min).", flush=True)

        # ---- STEP 4: WRITE ALL OUTPUTS ----
        frozen = pd.read_csv(FROZEN_OOF_CSV)

        # Verify our outer N0 & N0-Anchored match frozen exactly
        assert np.max(np.abs(oof_D_n0 - frozen["D_N0_ConstDepth_Pooled"].values)) < 1e-12
        assert np.max(np.abs(oof_z_n0 - frozen["z_N0_ConstDepth_Pooled"].values)) < 1e-12
        assert np.max(np.abs(oof_z_n0a - frozen["z_N0_Anchored_Convex"].values)) < 1e-10

        # 4a. tuning_gnn.csv
        pd.DataFrame(tuning_rows).to_csv(out_files["tuning"], index=False)

        # 4b. chosen_settings_gnn.csv
        pd.DataFrame(chosen_rows).to_csv(out_files["chosen"], index=False)

        # 4c. pred_gnn_tuned.csv
        pred_df = pd.DataFrame({
            "xs_uid": df_tr["xs_uid"].values,
            "river": df_tr["river"].values,
            "spatial_block": df_tr["spatial_block"].values,
            "node_id": df_tr["node_id"].values,
            "node_dist_out": df_tr["node_dist_out"].values,
            "swot_wse_p10_clean": h10,
            "D_survey_m": y_D,
            "z_bed_survey_m": y_z,
            "D_M5a_tuned": oof_D_tuned["M5a_RiverGNN_Raw"],
            "z_M5a_tuned": oof_z_tuned["M5a_RiverGNN_Raw"],
            "D_M5b_tuned": oof_D_tuned["M5b_PI_RiverGNN"],
            "z_M5b_tuned": oof_z_tuned["M5b_PI_RiverGNN"],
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

        # 4d. metrics_gnn.csv
        ug_m = (rivers == "Upper_Ganges_Padma")
        mh_m = (rivers == "Mahananda")
        all_m = np.ones(len(df_tr), dtype=bool)

        model_preds = [
            ("N0_ConstDepth_Pooled", oof_D_n0, oof_z_n0),
            ("N0_Anchored_Convex", oof_D_n0a, oof_z_n0a),
            ("N0_Anchored_Convex_Dswot", oof_Dswot_n0a, oof_z_n0a),
            ("M5a_RiverGNN_Raw_FrozenUntuned", frozen["D_M5a_RiverGNN_Raw"].values, frozen["z_M5a_RiverGNN_Raw"].values),
            ("M5b_PI_RiverGNN_FrozenUntuned", frozen["D_M5b_PI_RiverGNN"].values, frozen["z_M5b_PI_RiverGNN"].values),
            ("M5a_RiverGNN_Raw_Tuned", oof_D_tuned["M5a_RiverGNN_Raw"], oof_z_tuned["M5a_RiverGNN_Raw"]),
            ("M5b_PI_RiverGNN_Tuned", oof_D_tuned["M5b_PI_RiverGNN"], oof_z_tuned["M5b_PI_RiverGNN"]),
        ]
        metric_rows = []
        for subset_name, mask in [("All_n745", all_m), ("Upper_Ganges_n238", ug_m), ("Mahananda_n507", mh_m)]:
            for m_label, dp, zp in model_preds:
                md = eval_metrics(y_D[mask], dp[mask])
                mz = eval_metrics(y_z[mask], zp[mask])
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

        # 4e. compare_gnn.txt (block bootstrap B=2000 over 10 blocks + two-sided Wilcoxon)
        rng = np.random.default_rng(SEED)
        comp_specs = [
            # Depth comparisons (submerged depth D = h10 - z_hat vs D_survey_m)
            ("Depth (D_survey_m)", "M5a_Tuned vs N0 (ConstDepth_Pooled)", y_D, oof_D_tuned["M5a_RiverGNN_Raw"], oof_D_n0),
            ("Depth (D_survey_m)", "M5a_Tuned vs N0-Anchored (D_const)", y_D, oof_D_tuned["M5a_RiverGNN_Raw"], oof_D_n0a),
            ("Depth (D_survey_m)", "M5a_Tuned vs N0-Anchored (D_swot = h10 - z_N0a)", y_D, oof_D_tuned["M5a_RiverGNN_Raw"], oof_Dswot_n0a),
            ("Depth (D_survey_m)", "M5b_Tuned vs N0 (ConstDepth_Pooled)", y_D, oof_D_tuned["M5b_PI_RiverGNN"], oof_D_n0),
            ("Depth (D_survey_m)", "M5b_Tuned vs N0-Anchored (D_const)", y_D, oof_D_tuned["M5b_PI_RiverGNN"], oof_D_n0a),
            ("Depth (D_survey_m)", "M5b_Tuned vs N0-Anchored (D_swot = h10 - z_N0a)", y_D, oof_D_tuned["M5b_PI_RiverGNN"], oof_Dswot_n0a),
            ("Depth (D_survey_m)", "M5b_Tuned vs M5b_FrozenUntuned", y_D, oof_D_tuned["M5b_PI_RiverGNN"], frozen["D_M5b_PI_RiverGNN"].values),
            ("Depth (D_survey_m)", "M5a_Tuned vs M5a_FrozenUntuned", y_D, oof_D_tuned["M5a_RiverGNN_Raw"], frozen["D_M5a_RiverGNN_Raw"].values),
            ("Depth (D_survey_m)", "M5b_FrozenUntuned vs N0 (ConstDepth_Pooled)", y_D, frozen["D_M5b_PI_RiverGNN"].values, oof_D_n0),
            ("Depth (D_survey_m)", "M5b_FrozenUntuned vs N0-Anchored (D_swot)", y_D, frozen["D_M5b_PI_RiverGNN"].values, oof_Dswot_n0a),
            # Bed elevation comparisons (z_bed_survey_m)
            ("Bed (z_bed_survey_m)", "M5a_Tuned vs N0 (ConstDepth_Pooled)", y_z, oof_z_tuned["M5a_RiverGNN_Raw"], oof_z_n0),
            ("Bed (z_bed_survey_m)", "M5a_Tuned vs N0-Anchored (Convex)", y_z, oof_z_tuned["M5a_RiverGNN_Raw"], oof_z_n0a),
            ("Bed (z_bed_survey_m)", "M5b_Tuned vs N0 (ConstDepth_Pooled)", y_z, oof_z_tuned["M5b_PI_RiverGNN"], oof_z_n0),
            ("Bed (z_bed_survey_m)", "M5b_Tuned vs N0-Anchored (Convex)", y_z, oof_z_tuned["M5b_PI_RiverGNN"], oof_z_n0a),
            ("Bed (z_bed_survey_m)", "M5b_Tuned vs M5b_FrozenUntuned", y_z, oof_z_tuned["M5b_PI_RiverGNN"], frozen["z_M5b_PI_RiverGNN"].values),
            ("Bed (z_bed_survey_m)", "M5a_Tuned vs M5a_FrozenUntuned", y_z, oof_z_tuned["M5a_RiverGNN_Raw"], frozen["z_M5a_RiverGNN_Raw"].values),
            ("Bed (z_bed_survey_m)", "M5b_FrozenUntuned vs N0 (ConstDepth_Pooled)", y_z, frozen["z_M5b_PI_RiverGNN"].values, oof_z_n0),
            ("Bed (z_bed_survey_m)", "M5b_FrozenUntuned vs N0-Anchored (Convex)", y_z, frozen["z_M5b_PI_RiverGNN"].values, oof_z_n0a),
        ]

        comp_lines = [
            "PAIRED 10-BLOCK STATISTICAL COMPARISONS (compare_gnn.txt)",
            "=========================================================",
            f"Dataset: QC-cleaned primary n = {len(df_tr)} (UG = {int(ug_m.sum())}, MH = {int(mh_m.sum())}), 10 spatial blocks.",
            f"Sign convention: Delta_MAE = MAE(Model) - MAE(Baseline). Negative values indicate Model has LOWER MAE than Baseline.",
            f"Block bootstrap: B = {B_BOOT} resamples over the 10 spatial blocks (fixed RNG seed = {SEED}).",
            "Note on N0-Anchored depth definition:",
            "  - In cons_paperB_01_bathymetry_limits_cv.py (L688-L689), N0_Anchored_Convex stores:",
            "      z_N0_Anchored_Convex     = h_anc_convex - c_const  (convex anchor minus constant offset)",
            "      D_N0_Anchored_Convex     = d_pool                  (identical to N0_ConstDepth_Pooled)",
            "      Dswot_N0_Anchored_Convex = h10_cal - z_N0_Anchored_Convex  (implied depth below SWOT h10_cal)",
            "  - Both D_const and D_swot comparisons are reported below alongside Bed elevation (z_bed_survey_m).",
            "",
        ]
        for tgt, lbl, yt, pa, pb in comp_specs:
            st = block_compare(yt, pa, pb, blocks, rng, b_boot=B_BOOT)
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

        captured_warnings = [f"{w.category.__name__}: {w.message} ({w.filename}:{w.lineno})" for w in w_list]

    # 4f. run_log.txt
    t_total_all = time.perf_counter() - t_start_all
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
        f"UG/MH parquet: {IN_UG_MH_PARQUET}",
        f"LG parquet (feature intersection only): {IN_LG_PARQUET}",
        f"Frozen OOF CSV: {FROZEN_OOF_CSV}",
        f"QC-cleaned rows: {len(df_tr)} | Features: {len(feats_all)} | Outer blocks: {len(uniq_blocks)}",
        "",
        "SEEDS & DETERMINISM",
        "-------------------",
        f"Base SEED = {SEED}",
        "Inner loop (1 seed per inner fold b_in, identical across all 16 configs for paired comparison):",
        "  M5a_RiverGNN_Raw: SEED + int(b_in[-1])",
        "  M5b_PI_RiverGNN:  SEED + 100 + int(b_in[-1])",
        "Outer fold refit (exact 2-seed ensemble matching cons_paperB_01_bathymetry_limits_cv.py L735 & L754):",
        "  M5a_RiverGNN_Raw: SEED + sd_off * 17 + int(b_out[-1])        for sd_off in [0, 1]",
        "  M5b_PI_RiverGNN:  SEED + 100 + sd_off * 17 + int(b_out[-1])  for sd_off in [0, 1]",
        f"Block bootstrap RNG: np.random.default_rng({SEED}), B = {B_BOOT} resamples over 10 blocks.",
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
        "REQUIREMENT 5 — FIXED ORIGINAL SETTING VERIFICATION",
        "---------------------------------------------------",
    ]
    for k, v in diffs.items():
        log_lines.append(f"  {k}: {v:.10e}")
    log_lines.append(f"  Elapsed: {t_chk:.2f} s | Result: PASS (<= 0.01 m)")
    log_lines.append("")
    log_lines.append("REQUIREMENT 6 — TIMING BENCHMARK & ACTUAL RUNTIME")
    log_lines.append("-------------------------------------------------")
    log_lines.append(f"  Split tensor/graph prep time: {t_prep:.4f} s")
    for (ml, hid, ep), dt in sorted(timings.items()):
        log_lines.append(f"  Single fit {ml} (hid={hid:2d}, epochs={ep:3d}): {dt:.4f} s")
    log_lines.append(f"  Estimated total run time: {est_total_sec:.1f} s ({est_total_sec/60.0:.2f} min)")
    log_lines.append(f"  Actual nested tuning time: {t_tune:.1f} s ({t_tune/60.0:.2f} min)")
    log_lines.append(f"  Total script wall-clock time: {t_total_all:.1f} s ({t_total_all/60.0:.2f} min)")
    log_lines.append("")
    log_lines.append(f"WARNINGS CAPTURED ({len(captured_warnings)})")
    log_lines.append("------------------")
    if captured_warnings:
        # Deduplicate while preserving counts
        counts = {}
        for w in captured_warnings:
            counts[w] = counts.get(w, 0) + 1
        for msg, cnt in counts.items():
            log_lines.append(f"  [{cnt}x] {msg}")
    else:
        log_lines.append("  None.")
    log_lines.append("")
    log_lines.append("ERRORS: None.")

    with open(out_files["log"], "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    print("\n=== ALL STEP 4 FILES WRITTEN SUCCESSFULLY ===", flush=True)
    for k, p in out_files.items():
        print(f"  {k:8s}: {p} ({p.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    main()
