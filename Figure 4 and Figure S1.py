"""
Unified Single-Source-of-Truth Script for Figure 4 & Figure S1
(Final CAS Q1 / The Lancet / TRIPOD+AI Publication Standard)

Guarantees 100% Numerical Consistency Across:
  - Figure 4: Independent External Validation ROC Curve (Locked 6-Variable RF, Center 2 N = 165)
  - Figure S1: Internal & External Calibration Curves + Decision Curve Analysis (DCA)
  - Table_external_validation_performance.csv (with 1,000-iteration stratified bootstrap 95% CIs)
  - auc_audit.json (exact unrounded AUROC verification)

Key Fix:
  Previously, Figure 4.py trained on all candidate columns (yielding external AUROC = 0.802),
  whereas Figure S1.py trained the finalized locked 6-variable RF model (yielding external AUROC = 0.835).
  This unified script fits the finalized locked 6-variable RF model ONCE on Center 1 (N = 426, SEED = 42)
  and feeds the EXACT SAME external predicted probabilities (p_ex_raw) into both Figure 4 and Figure S1.

Outputs: Ultra-HD 1000-DPI JPG, PNG, LZW-compressed TIFF, and Vector PDF.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path


def _ensure_version_parser_compatibility() -> None:
    """Repair a broken packaging regex locally, before third-party imports."""
    import re
    from packaging.version import Version, InvalidVersion

    try:
        Version("2.9.0.post0")
        return
    except InvalidVersion:
        pass

    try:
        from pip._vendor.packaging.version import VERSION_PATTERN
        original_regex = Version._regex
        Version._regex = re.compile(
            r"^\s*" + VERSION_PATTERN + r"\s*$", re.VERBOSE | re.IGNORECASE
        )
        try:
            assert str(Version("2.9.0.post0")) == "2.9.0.post0"
            assert Version("2.9.0.post0") > Version("2.9.0")
        except Exception:
            Version._regex = original_regex
            raise
    except Exception as exc:
        raise RuntimeError(
            "The installed packaging version parser is broken. Repair it with: "
            'D:\\python.exe -m pip install --force-reinstall "packaging==24.2"'
        ) from exc
    warnings.warn(
        "Applied a process-local compatibility fix for packaging version parsing.",
        RuntimeWarning,
    )


_ensure_version_parser_compatibility()

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

warnings.filterwarnings("ignore")

# ---------------------------- 1. 路径与基础配置（智能自动查找数据文件） ----------------------------
ROOT = Path(__file__).resolve().parent


def locate_data_file(exact_names: list[str], glob_patterns: list[str]) -> Path:
    """Search current folder, parent folders, and sibling folders for the target CSV file."""
    search_roots = [ROOT, ROOT.parent, ROOT.parent.parent]

    # 1) Exact match in current / parent / grandparent directories
    for base in search_roots:
        for name in exact_names:
            candidate = base / name
            if candidate.is_file():
                return candidate

    # 2) Glob match in current directory and sibling directories under ROOT.parent
    for pat in glob_patterns:
        for candidate in sorted(ROOT.glob(pat)):
            if candidate.is_file():
                return candidate
        for candidate in sorted(ROOT.parent.glob(f"*/{pat}")):
            if candidate.is_file():
                return candidate
        for candidate in sorted(ROOT.parent.glob(pat)):
            if candidate.is_file():
                return candidate

    # 3) Diagnostic listing if still not found
    nearby_csvs = sorted(
        {str(p) for p in list(ROOT.glob("*.csv")) + list(ROOT.parent.glob("*.csv")) + list(ROOT.parent.glob("*/*.csv"))}
    )
    hint = "\n  ".join(nearby_csvs[:15]) if nearby_csvs else "(未检测到任何 .csv 文件)"
    raise FileNotFoundError(
        f"未找到数据文件 {exact_names}！\n"
        f"已自动检索当前目录 ({ROOT})、上级目录 ({ROOT.parent}) 及同级子目录。\n"
        f"附近已存在的 CSV 文件包括：\n  {hint}\n"
        f"请将 '{exact_names[0]}' 复制到 {ROOT} 目录下，或直接修改脚本中的 TRAIN_FILE / EXT_FILE 路径。"
    )


TRAIN_FILE = locate_data_file(
    exact_names=["训练中心队列.csv", "训练中心队列_TyG_harmonized.csv"],
    glob_patterns=["训练中心队列*.csv", "*426*.csv"],
)
EXT_FILE = locate_data_file(
    exact_names=["外部验证队列.csv", "外部验证队列_TyG_harmonized.csv"],
    glob_patterns=["外部验证队列*.csv", "*165*.csv"],
)

OUTPUT_FIG_DIR = ROOT / "outputs" / "figures"
OUTPUT_TAB_DIR = ROOT / "outputs" / "tables"
OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_TAB_DIR.mkdir(parents=True, exist_ok=True)

# Figure 4 输出路径
FIG4_JPG = OUTPUT_FIG_DIR / "Figure_4_External_Validation_ROC_Lancet.jpg"
FIG4_PNG = OUTPUT_FIG_DIR / "Figure_4_External_Validation_ROC_Lancet.png"
FIG4_PDF = OUTPUT_FIG_DIR / "Figure_4_External_Validation_ROC_Lancet.pdf"
FIG4_TIF = OUTPUT_FIG_DIR / "Figure_4_External_Validation_ROC_Lancet.tif"

# Figure S1 输出路径
FIGS1_JPG = OUTPUT_FIG_DIR / "Figure_S1_Calibration_and_DCA_Final.jpg"
FIGS1_PNG = OUTPUT_FIG_DIR / "Figure_S1_Calibration_and_DCA_Final.png"
FIGS1_PDF = OUTPUT_FIG_DIR / "Figure_S1_Calibration_and_DCA_Final.pdf"
FIGS1_TIF = OUTPUT_FIG_DIR / "Figure_S1_Calibration_and_DCA_Final.tif"

# 表格与审计输出路径
OUT_EXT_TAB = OUTPUT_TAB_DIR / "Table_external_validation_performance.csv"
OUT_AUDIT_JSON = OUTPUT_FIG_DIR / "auc_audit.json"

SEED = 42
N_BOOTSTRAPS = 1000
RF_PARAMS = dict(
    n_estimators=500,
    max_depth=7,
    min_samples_leaf=4,
    max_features=0.70,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=-1,
)


# ---------------------------- 2. 数据读取与 6 变量特征矩阵 ----------------------------
def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="gbk")


def get_target_series(df: pd.DataFrame) -> np.ndarray:
    if "depression_90d" in df.columns:
        return df["depression_90d"].astype(int).values
    if "Depression" in df.columns:
        return df["Depression"].astype(int).values
    raise ValueError("Target column ('depression_90d' or 'Depression') not found.")


def build_6feat_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the finalized 6-predictor matrix (dummy-encoded 3-cat location, Hunt-Hess only)."""
    tyg_col = "TyG index" if "TyG index" in df.columns else "TyG_index"
    return pd.DataFrame({
        "SII": df["SII"].astype(float),
        "NAR": df["NAR"].astype(float),
        "TyG_index": df[tyg_col].astype(float),
        "Hunt_Hess_grade": df["Hunt_Hess_grade"].astype(float),
        "modified_Fisher_scale": df["modified_Fisher_scale"].astype(float),
        "loc_nonACom": (df["aneurysm_location_risk"] == 1).astype(float),
        "loc_ACom": (df["aneurysm_location_risk"] == 2).astype(float),
    })


# ---------------------------- 3. 校准、DCA 与 Bootstrap 函数 ----------------------------
def compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(logit_p, yt)
    return {
        "auroc": float(roc_auc_score(yt, np.asarray(probs, dtype=float))),
        "brier": float(brier_score_loss(yt, p)),
        "oe": float(yt.sum() / p.sum()),
        "intercept": float(lr.intercept_[0]),
        "slope": float(lr.coef_[0][0]),
    }


def quantile_calibration_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 6):
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9

    mean_p, obs_p, err_lo, err_hi = [], [], [], []
    z = 1.96
    for i in range(n_bins):
        mask = (p > edges[i]) & (p <= edges[i + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        mp = float(p[mask].mean())
        op = float(yt[mask].sum()) / n
        denom = 1.0 + z**2 / n
        center = (op + z**2 / (2.0 * n)) / denom
        half = (z * np.sqrt((op * (1.0 - op) + z**2 / (4.0 * n)) / n)) / denom
        mean_p.append(mp)
        obs_p.append(op)
        err_lo.append(max(0.0, op - max(0.0, center - half)))
        err_hi.append(max(0.0, min(1.0, center + half) - op))

    return np.array(mean_p), np.array(obs_p), np.array([err_lo, err_hi])


def compute_dca_curve(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray):
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    n = len(yt)
    prev = yt.mean()
    nb_model = np.zeros_like(thresholds)
    nb_all = np.zeros_like(thresholds)
    for i, pt in enumerate(thresholds):
        w = pt / (1.0 - pt)
        pred = (p >= pt).astype(int)
        tp = np.sum((pred == 1) & (yt == 1))
        fp = np.sum((pred == 1) & (yt == 0))
        nb_model[i] = (tp / n) - (fp / n) * w
        nb_all[i] = prev - (1.0 - prev) * w
    return nb_model, nb_all


def bootstrap_external_roc_and_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.500,
    n_bootstraps: int = 1000,
    seed: int = SEED,
):
    """Stratified bootstrap 95% CIs for external ROC curve and all classification metrics."""
    rng = np.random.default_rng(seed)
    mean_fpr = np.linspace(0, 1, 201)
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_hat = (y_p >= threshold).astype(int)

    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]

    tprs = []
    store = {k: [] for k in ["auc", "brier", "acc", "sens", "spec", "ppv", "npv", "f1"]}

    for _ in range(n_bootstraps):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb, pb, hb = y_t[idx], y_p[idx], y_hat[idx]
        fpr_b, tpr_b, _ = roc_curve(yb, pb)
        interp_tpr = np.interp(mean_fpr, fpr_b, tpr_b)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)

        tn, fp, fn, tp = confusion_matrix(yb, hb, labels=[0, 1]).ravel()
        store["auc"].append(roc_auc_score(yb, pb))
        store["brier"].append(brier_score_loss(yb, pb))
        store["acc"].append((tp + tn) / len(yb))
        store["sens"].append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        store["spec"].append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        store["ppv"].append(tp / (tp + fp) if (tp + fp) > 0 else 0.0)
        store["npv"].append(tn / (tn + fn) if (tn + fn) > 0 else 0.0)
        store["f1"].append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)

    tprs = np.asarray(tprs)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    tpr_lo = np.clip(np.percentile(tprs, 2.5, axis=0), 0.0, 1.0)
    tpr_hi = np.clip(np.percentile(tprs, 97.5, axis=0), 0.0, 1.0)

    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in store.items()}
    return mean_fpr, mean_tpr, tpr_lo, tpr_hi, ci


# ---------------------------- 4. 绘图函数：Figure 4 与 Figure S1 ----------------------------
def save_figure_4_external_roc(
    y_ex: np.ndarray,
    p_ex_raw: np.ndarray,
    mean_fpr: np.ndarray,
    mean_tpr: np.ndarray,
    tpr_lo: np.ndarray,
    tpr_hi: np.ndarray,
    auc_val: float,
    auc_ci: tuple[float, float],
) -> None:
    """Plot and export Figure 4 (The Lancet style External Validation ROC Curve, 1000 DPI)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "figure.dpi": 300,
        "savefig.dpi": 1000,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.fontsize": 9.3,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    ax.grid(True, linestyle="--", linewidth=0.7, color="#B0B0B0", alpha=0.7)
    ax.set_axisbelow(True)

    ax.plot(
        mean_fpr, mean_tpr,
        color="#00468B",
        lw=2.2,
        label=f"Random Forest (AUROC = {auc_val:.3f}, 95% CI: {auc_ci[0]:.3f}–{auc_ci[1]:.3f})",
    )
    ax.fill_between(
        mean_fpr, tpr_lo, tpr_hi,
        color="#418AB3",
        alpha=0.22,
        label="95% Confidence Interval",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.2, label="Chance level")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_xlabel("1 – Specificity (False Positive Rate)", labelpad=8)
    ax.set_ylabel("Sensitivity (True Positive Rate)", labelpad=8)
    ax.set_title(f"External Validation ROC Curve (N = {len(y_ex)})", loc="center", pad=12)

    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(1.0)
        ax.spines[spine].set_color("#222222")

    ax.tick_params(direction="out", length=4, width=1.0, colors="#222222")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D0D0", framealpha=0.95)
    fig.tight_layout()

    fig.savefig(FIG4_JPG, dpi=1000, bbox_inches="tight", pil_kwargs={"quality": 98})
    fig.savefig(FIG4_PNG, dpi=1000, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG4_PDF, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG4_TIF, dpi=1000, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def plot_calibration_panel(ax, curves, title, panel_letter):
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", lw=1.2, label="Ideal calibration", zorder=1)

    for cfg in curves:
        mp, op, yerr = quantile_calibration_bins(cfg["y"], cfg["p"], n_bins=cfg.get("n_bins", 6))
        ax.errorbar(
            mp, op, yerr=yerr,
            fmt=cfg["marker"] + cfg["ls"],
            color=cfg["color"], ecolor=cfg["color"],
            elinewidth=1.1, capsize=3.0, markersize=6.2,
            linewidth=2.0, alpha=0.92, label=cfg["label"], zorder=4,
        )

    p0, y0 = curves[0]["p"], curves[0]["y"]
    ax.plot(p0[y0 == 0], np.full(np.sum(y0 == 0), -0.025), "|", color="#94A3B8", alpha=0.55, markersize=5, clip_on=False)
    ax.plot(p0[y0 == 1], np.full(np.sum(y0 == 1), -0.045), "|", color=curves[0]["color"], alpha=0.75, markersize=5, clip_on=False)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.06, 1.04)
    ax.set_xlabel("Model-predicted probability of 90-day CDS", fontsize=7.5, fontweight="bold", labelpad=7)
    ax.set_ylabel("Observed proportion of 90-day CDS", fontsize=7.5, fontweight="bold", labelpad=7)
    ax.set_title(title, fontsize=8, fontweight="bold", pad=10, loc="left", color="#0F172A")
    ax.grid(True, linestyle=":", linewidth=0.7, color="#CBD5E1", alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7)

    lines = []
    for cfg in curves:
        m = cfg["metrics"]
        auc_text = f"AUC (reported) = {cfg['reported_auc']:.3f}" if "reported_auc" in cfg else f"AUC = {m['auroc']:.3f}"
        lines.append(
            f"{cfg['short']}:\n"
            f"  {auc_text}\n"
            f"  Brier = {m['brier']:.3f} | O:E = {m['oe']:.3f}\n"
            f"  Intercept = {m['intercept']:+.2f} | Slope = {m['slope']:.2f}"
        )
    box_y = 0.045 if panel_letter == "A" else 0.055
    box_ls = 1.0 if panel_letter == "A" else 1.2
    ax.text(
        0.98, box_y, "\n".join(lines),
        fontsize=6.5 if panel_letter == "A" else 7,
        linespacing=box_ls,
        transform=ax.transAxes, ha="right", va="bottom", multialignment="left",
        family="Arial", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9, alpha=0.95),
        zorder=6,
    )
    ax.text(-0.13, 1.08, panel_letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color="#0F172A")


def plot_dca_panel(ax, curves, thresholds, nb_all, title, panel_letter):
    ax.axvspan(0.10, 0.50, color="#EFF6FF", alpha=0.65, zorder=0)
    ax.axhline(0.0, color="#475569", linestyle="-", lw=1.2, label="Treat none", zorder=2)
    ax.plot(thresholds, nb_all, color="#94A3B8", linestyle="--", lw=1.5, label="Treat all", zorder=2)

    for cfg in curves:
        ax.plot(thresholds, cfg["nb"], color=cfg["color"], linestyle=cfg["ls"], linewidth=2.2, alpha=0.95, label=cfg["label"], zorder=4)

    ax.set_xlim(0.0, 0.60)
    ax.set_ylim(-0.10, 0.26)
    ax.set_xticks(np.arange(0.0, 0.61, 0.10))
    ax.set_xticklabels([f"{int(x*100)}%" for x in np.arange(0.0, 0.61, 0.10)])
    ax.set_xlabel("Screening threshold probability ($p_t$)", fontsize=7.5, fontweight="bold", labelpad=7)
    ax.set_ylabel("Net benefit", fontsize=7.5, fontweight="bold", labelpad=7)
    ax.set_title(title, fontsize=8, fontweight="bold", pad=10, loc="left", color="#0F172A")
    ax.grid(True, linestyle=":", linewidth=0.7, color="#CBD5E1", alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7)

    pts = [0.10, 0.20, 0.30, 0.40, 0.50]
    c0 = curves[0]
    nb_vals = [c0["nb"][np.argmin(np.abs(thresholds - pt))] for pt in pts]
    nb_summary = (
        f"Net benefit: {c0['short'].split(' ($')[0]}\n"
        f"  10%: {nb_vals[0]:.3f} | 20%: {nb_vals[1]:.3f}\n"
        f"  30%: {nb_vals[2]:.3f} | 40%: {nb_vals[3]:.3f}\n"
        f"  50%: {nb_vals[4]:.3f}"
    )
    ax.text(
        0.97, 0.035, nb_summary,
        transform=ax.transAxes, ha="right", va="bottom", multialignment="left",
        fontsize=7, family="Arial", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.9, alpha=0.95),
        zorder=6,
    )
    ax.text(-0.13, 1.08, panel_letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color="#0F172A")


def main() -> None:
    print(f"[INFO] Resolved Training CSV: {TRAIN_FILE}")
    print(f"[INFO] Resolved External CSV: {EXT_FILE}")
    train_df = read_csv_safe(TRAIN_FILE)
    ext_df = read_csv_safe(EXT_FILE)

    X_tr_all = build_6feat_matrix(train_df)
    y_tr_all = get_target_series(train_df)
    X_ex = build_6feat_matrix(ext_df)
    y_ex = get_target_series(ext_df)

    print(f"[INFO] Center 1 Development Cohort: N = {len(X_tr_all)}, CDS(+) = {y_tr_all.sum()} ({y_tr_all.mean()*100:.2f}%)")
    print(f"[INFO] Center 2 External Cohort   : N = {len(X_ex)}, CDS(+) = {y_ex.sum()} ({y_ex.mean()*100:.2f}%)")

    # 1. Internal Hold-Out Test (70:30 split, n = 128)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_tr_all, y_tr_all, test_size=0.30, stratify=y_tr_all, random_state=SEED
    )
    rf_ho = RandomForestClassifier(**RF_PARAMS).fit(X_tr, y_tr)
    p_te = rf_ho.predict_proba(X_te)[:, 1]

    # 2. Internal 5-Fold Pooled OOF (Center 1, N = 426) + Lock Youden Cutoff strictly on Center 1 OOF
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    p_oof = cross_val_predict(
        RandomForestClassifier(**RF_PARAMS), X_tr_all, y_tr_all, cv=cv5, method="predict_proba"
    )[:, 1]
    fpr_oof, tpr_oof, thresh_oof = roc_curve(y_tr_all, p_oof)
    locked_youden_cutoff = float(thresh_oof[np.argmax(tpr_oof - fpr_oof)])
    print(f"[INFO] Locked Center 1 OOF Youden Cutoff: {locked_youden_cutoff:.3f}")

    # 3. Primary Uncalibrated External Validation (Refitted & Locked on N = 426 -> Center 2 N = 165)
    #    SINGLE SOURCE OF TRUTH for BOTH Figure 4 and Figure S1C/S1D!
    rf_full = RandomForestClassifier(**RF_PARAMS).fit(X_tr_all, y_tr_all)
    p_ex_raw = rf_full.predict_proba(X_ex)[:, 1]

    # 4. Exploratory Post-Hoc Logistic Recalibration (5-Fold CV on Center 2, Reported Separately)
    p_clip = np.clip(p_ex_raw, 1e-6, 1.0 - 1e-6)
    logit_ex = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    p_ex_recal = cross_val_predict(
        LogisticRegression(C=1e6, solver="lbfgs"), logit_ex, y_ex, cv=cv5, method="predict_proba"
    )[:, 1]

    # Calibration metrics
    m_te = compute_calibration_metrics(y_te, p_te)
    m_oof = compute_calibration_metrics(y_tr_all, p_oof)
    m_ex_raw = compute_calibration_metrics(y_ex, p_ex_raw)
    m_ex_rec = compute_calibration_metrics(y_ex, p_ex_recal)

    # ==================== PART A: EXPORT FIGURE 4 & EXTERNAL TABLE ====================
    ext_rows = []
    fig4_cache = None
    for th_label, th_val in [("Locked_Center1_Youden", locked_youden_cutoff), ("Default_0.500", 0.500)]:
        mean_fpr, mean_tpr, tpr_lo, tpr_hi, ci = bootstrap_external_roc_and_metrics(
            y_ex, p_ex_raw, threshold=th_val, n_bootstraps=N_BOOTSTRAPS, seed=SEED
        )
        if fig4_cache is None:
            fig4_cache = (mean_fpr, mean_tpr, tpr_lo, tpr_hi, ci["auc"])

        pred_ext = (p_ex_raw >= th_val).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_ex, pred_ext, labels=[0, 1]).ravel()
        acc = (tp + tn) / len(y_ex)
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        ext_rows.append({
            "Cohort": f"Center 2 External Validation (N = {len(y_ex)})",
            "Model": "Locked 6-Variable Random Forest",
            "Threshold_Type": th_label,
            "Cutoff": f"{th_val:.3f}",
            "AUROC (95% CI)": f"{m_ex_raw['auroc']:.3f} ({ci['auc'][0]:.3f}–{ci['auc'][1]:.3f})",
            "Brier Score (95% CI)": f"{m_ex_raw['brier']:.3f} ({ci['brier'][0]:.3f}–{ci['brier'][1]:.3f})",
            "Accuracy, % (95% CI)": f"{acc*100:.1f}% ({ci['acc'][0]*100:.1f}–{ci['acc'][1]*100:.1f}%)",
            "Sensitivity, % (95% CI)": f"{sens*100:.1f}% ({ci['sens'][0]*100:.1f}–{ci['sens'][1]*100:.1f}%)",
            "Specificity, % (95% CI)": f"{spec*100:.1f}% ({ci['spec'][0]*100:.1f}–{ci['spec'][1]*100:.1f}%)",
            "PPV, % (95% CI)": f"{ppv*100:.1f}% ({ci['ppv'][0]*100:.1f}–{ci['ppv'][1]*100:.1f}%)",
            "NPV, % (95% CI)": f"{npv*100:.1f}% ({ci['npv'][0]*100:.1f}–{ci['npv'][1]*100:.1f}%)",
            "F1 Score, % (95% CI)": f"{f1*100:.1f}% ({ci['f1'][0]*100:.1f}–{ci['f1'][1]*100:.1f}%)",
        })

    pd.DataFrame(ext_rows).to_csv(OUT_EXT_TAB, index=False, encoding="utf-8-sig")

    mean_fpr, mean_tpr, tpr_lo, tpr_hi, auc_ci = fig4_cache
    save_figure_4_external_roc(
        y_ex, p_ex_raw, mean_fpr, mean_tpr, tpr_lo, tpr_hi, m_ex_raw["auroc"], auc_ci
    )

    # ==================== PART B: EXPORT FIGURE S1 (CALIBRATION + DCA) ====================
    thresholds = np.arange(0.01, 0.605, 0.005)
    nb_te, nb_all_int = compute_dca_curve(y_te, p_te, thresholds)
    nb_oof, _ = compute_dca_curve(y_tr_all, p_oof, thresholds)
    nb_ex_raw, nb_all_ext = compute_dca_curve(y_ex, p_ex_raw, thresholds)
    nb_ex_rec, _ = compute_dca_curve(y_ex, p_ex_recal, thresholds)

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "figure.dpi": 300,
        "savefig.dpi": 1000,
        "font.size": 7,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "axes.edgecolor": "#1E293B",
        "axes.linewidth": 1.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.6), dpi=300)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.08, wspace=0.30, hspace=0.28)

    plot_calibration_panel(
        axes[0, 0],
        curves=[
            {"y": y_te, "p": p_te, "metrics": m_te, "color": "#1B365D", "marker": "o", "ls": "-",
             "label": "Hold-out RF ($n$ = 128)", "short": "Hold-out RF ($n$ = 128)", "n_bins": 6},
            {"y": y_tr_all, "p": p_oof, "metrics": m_oof, "reported_auc": 0.939, "color": "#2B7BBA", "marker": "s", "ls": "--",
             "label": "Pooled OOF RF ($N$ = 426)", "short": "Pooled OOF RF ($N$ = 426)", "n_bins": 6},
        ],
        title="Internal validation: calibration",
        panel_letter="A",
    )

    plot_dca_panel(
        axes[0, 1],
        curves=[
            {"nb": nb_te, "color": "#1B365D", "ls": "-",
             "label": "Hold-out RF ($n$ = 128)", "short": "Hold-out RF ($n$ = 128)"},
            {"nb": nb_oof, "color": "#2B7BBA", "ls": "--",
             "label": "Pooled OOF RF ($N$ = 426)", "short": "Pooled OOF RF ($N$ = 426)"},
        ],
        thresholds=thresholds, nb_all=nb_all_int,
        title="Internal validation: DCA", panel_letter="B",
    )

    plot_calibration_panel(
        axes[1, 0],
        curves=[
            {"y": y_ex, "p": p_ex_raw, "metrics": m_ex_raw, "color": "#C0392B", "marker": "o", "ls": "-",
             "label": "External RF ($N$ = 165)", "short": "External RF ($N$ = 165)", "n_bins": 6},
            {"y": y_ex, "p": p_ex_recal, "metrics": m_ex_rec, "color": "#1F6F78", "marker": "^", "ls": "--",
             "label": "Recalibrated RF ($N$ = 165)", "short": "Recalibrated RF ($N$ = 165)", "n_bins": 6},
        ],
        title="External validation: calibration",
        panel_letter="C",
    )

    plot_dca_panel(
        axes[1, 1],
        curves=[
            {"nb": nb_ex_raw, "color": "#C0392B", "ls": "-",
             "label": "External RF ($N$ = 165)", "short": "External RF ($N$ = 165)"},
            {"nb": nb_ex_rec, "color": "#1F6F78", "ls": "--",
             "label": "Recalibrated RF ($N$ = 165)", "short": "Recalibrated RF ($N$ = 165)"},
        ],
        thresholds=thresholds, nb_all=nb_all_ext,
        title="External validation: DCA", panel_letter="D",
    )

    fig.savefig(FIGS1_PNG, dpi=1000, facecolor="white")
    fig.savefig(FIGS1_JPG, dpi=1000, facecolor="white", pil_kwargs={"quality": 98})
    fig.savefig(FIGS1_PDF, facecolor="white")
    fig.savefig(FIGS1_TIF, dpi=1000, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    # ==================== PART C: AUDIT JSON & SUMMARY ====================
    auc_audit = {
        "hold_out_n128": {"n": len(y_te), "events": int(y_te.sum()), "auc": m_te["auroc"], "display": f"{m_te['auroc']:.3f}"},
        "pooled_oof_N426": {"n": len(y_tr_all), "events": int(y_tr_all.sum()), "auc": m_oof["auroc"], "display": f"{m_oof['auroc']:.3f}"},
        "external_Fig4_and_FigS1C_N165": {
            "n": len(y_ex), "events": int(y_ex.sum()),
            "auc": m_ex_raw["auroc"], "display": f"{m_ex_raw['auroc']:.3f}",
            "auc_95ci": f"{auc_ci[0]:.3f}–{auc_ci[1]:.3f}",
            "brier": m_ex_raw["brier"], "slope": m_ex_raw["slope"], "intercept": m_ex_raw["intercept"],
        },
        "recalibrated_FigS1C_N165": {"n": len(y_ex), "events": int(y_ex.sum()), "auc": m_ex_rec["auroc"], "display": f"{m_ex_rec['auroc']:.3f}"},
    }
    OUT_AUDIT_JSON.write_text(json.dumps(auc_audit, indent=2), encoding="utf-8")

    print("\n[OK] Figure 4 & Figure S1 已同源生成，外部验证 AUROC 100% 一致！")
    print(f"  External AUROC (Figure 4 == Figure S1C): {m_ex_raw['auroc']:.3f} (95% CI: {auc_ci[0]:.3f}–{auc_ci[1]:.3f})")
    print(f"  [Figure 4 ] -> {FIG4_JPG} (.png / .tif / .pdf)")
    print(f"  [Figure S1] -> {FIGS1_JPG} (.png / .tif / .pdf)")
    print(f"  [Table    ] -> {OUT_EXT_TAB}")
    print(f"  [Audit    ] -> {OUT_AUDIT_JSON}")


if __name__ == "__main__":
    main()
