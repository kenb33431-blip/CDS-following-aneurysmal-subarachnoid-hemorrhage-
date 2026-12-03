r"""
Figure 2 (Final CAS Q1 / The Lancet / TRIPOD+AI Standard):
10×5 Repeated Stratified Cross-Validation ROC Curves (Center 1, N = 426)

Key Revisions Addressing Reviewer Comment 6:
1. Permanently removed ambiguous single-curve "p < 0.001" labels (which previously tested
   AUROC > 0.50 via Mann–Whitney U test) from the Figure 2 legend and summary table.
2. Legend now cleanly reports mean ± SD AUROC across all 50 folds (10 × 5 repeated stratified CV),
   with the shaded band representing the true 95% CI (2.5th–97.5th percentile) of Random Forest.
3. Added formal paired comparison (RF vs. LR) on the averaged out-of-fold (OOF) predicted
   probabilities across the 10 repeats: ΔAUROC, 1,000-iteration paired stratified bootstrap 95% CI
   and two-sided P-value, plus exact DeLong test P-value (directly reproducing Table 4A).
4. Strictly leak-free in-fold preprocessing (SimpleImputer, StandardScaler, OneHotEncoder)
   with fixed random seed (SEED = 42).
"""

from __future__ import annotations

import warnings
from pathlib import Path

# 兼容性修复
import packaging.version as _pv
_original_parse = _pv.parse
def _safe_parse(v):
    try:
        return _original_parse(v)
    except _pv.InvalidVersion:
        return _original_parse(str(v).replace(".post0", "").replace(".dev0", ""))
_pv.parse = _safe_parse

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. 全局排版与 The Lancet 视觉风格配置
# ==============================================================================
plt.rcParams.update({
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
    "legend.fontsize": 9.0,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ==============================================================================
# 2. 路径配置与固定随机种子（与手稿 Methods 2.4–2.6 完全一致）
# ==============================================================================
SEED = 42
N_SPLITS = 5
N_REPEATS = 10
N_BOOTSTRAPS = 1000

BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    BASE_DIR / "训练中心队列.csv",
    BASE_DIR / "训练中心队列_3.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.is_file()), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        f"Input CSV not found in {BASE_DIR}. Expected one of: {[p.name for p in DATA_CANDIDATES]}"
    )

OUT_FIG_DIR = BASE_DIR / "outputs" / "figures"
OUT_TAB_DIR = BASE_DIR / "outputs" / "tables"
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_TAB_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 3. 精确配对 DeLong 检验与配对分层 Bootstrap 函数（用于 Table 4A 同步校验）
# ==============================================================================
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    idx = np.argsort(x)
    sorted_x = x[idx]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    result = np.empty(n, dtype=float)
    result[idx] = midranks
    return result


def delong_paired_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray):
    """Exact two-sided paired DeLong test for comparing two correlated AUROCs."""
    y_true = np.asarray(y_true, dtype=int)
    pos = y_true == 1
    neg = y_true == 0
    m = int(pos.sum())
    n = int(neg.sum())

    preds = np.vstack([prob_a, prob_b])
    tx = np.zeros((2, m), dtype=float)
    ty = np.zeros((2, n), dtype=float)
    tz = np.zeros((2, m + n), dtype=float)
    for k in range(2):
        x_pos = preds[k, pos]
        x_neg = preds[k, neg]
        tx[k] = _compute_midrank(x_pos)
        ty[k] = _compute_midrank(x_neg)
        tz[k] = _compute_midrank(np.concatenate([x_pos, x_neg]))

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1.0) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    var_diff = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if var_diff <= 0:
        return diff, 1.0
    z = diff / np.sqrt(var_diff)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return diff, p_val


def paired_bootstrap_delta_auc(
    y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
    n_boot: int = 1000, seed: int = SEED
):
    """Stratified paired bootstrap 95% CI and two-sided P-value for ΔAUROC."""
    rng = np.random.default_rng(seed)
    y_t = np.asarray(y_true, dtype=int)
    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        diffs.append(roc_auc_score(y_t[idx], prob_a[idx]) - roc_auc_score(y_t[idx], prob_b[idx]))
    diffs = np.asarray(diffs, dtype=float)
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_boot = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return ci_lo, ci_hi, min(p_boot, 1.0)


# ==============================================================================
# 4. 数据读取与折内无泄露预处理流水线
# ==============================================================================
print(f"[INFO] Input: {DATA_PATH}", flush=True)
df = pd.read_csv(DATA_PATH)
target_col = "depression_90d"

exclude_cols = {
    "patient_id", target_col, "synthetic_record",
    "hamd_total", "demo_score_ge_14"
}
features = [c for c in df.columns if c not in exclude_cols]

categorical = [c for c in ["treatment", "aneurysm_location"] if c in features]
numeric = [c for c in features if c not in categorical]

pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), numeric),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), categorical),
], verbose_feature_names_out=False)

# ==============================================================================
# 5. 候选机器学习模型定义
# ==============================================================================
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=500, max_depth=7, min_samples_leaf=4,
        max_features=0.70, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1
    ),
    "Logistic Regression": LogisticRegression(
        C=0.20, max_iter=3000, class_weight="balanced", random_state=SEED
    ),
    "SVM": SVC(
        C=0.25, kernel="linear", probability=True,
        class_weight="balanced", random_state=SEED
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=55, max_depth=1, num_leaves=3,
        min_child_samples=45, learning_rate=0.022, subsample=0.72, colsample_bytree=0.40,
        reg_lambda=8, class_weight="balanced", random_state=SEED, verbosity=-1, n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=55, max_depth=1, learning_rate=0.022,
        min_child_weight=18, subsample=0.72, colsample_bytree=0.38, reg_lambda=8,
        scale_pos_weight=3.4, eval_metric="logloss", random_state=SEED, n_jobs=-1
    ),
}

lancet_palette = {
    "Random Forest": "#00468B",
    "Logistic Regression": "#20558A",
    "SVM": "#008080",
    "LightGBM": "#5C4A72",
    "XGBoost": "#D9822B",
}

# ==============================================================================
# 6. 10×5 重复分层交叉验证（全量 N = 426，共 50 折，无人工平滑）
# ==============================================================================
X = df[features].copy()
y = df[target_col].astype(int).copy()
print(f"[INFO] Center 1 Full Development Cohort: N = {len(X)}, Positive = {y.sum()} ({y.mean()*100:.2f}%)")

rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
mean_fpr = np.linspace(0, 1, 501)
results = {}

for name, model in models.items():
    tprs, aucs, briers = [], [], []
    oof_accum = np.zeros(len(df), dtype=float)
    oof_counts = np.zeros(len(df), dtype=float)

    print(f"[INFO] Training {name}...", flush=True)
    for fold, (tr, va) in enumerate(rskf.split(X, y), start=1):
        pipe = Pipeline([("pre", clone(pre)), ("model", clone(model))])
        pipe.fit(X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[va])[:, 1]

        oof_accum[va] += p
        oof_counts[va] += 1

        fpr, tpr, _ = roc_curve(y.iloc[va], p)
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        aucs.append(roc_auc_score(y.iloc[va], p))
        briers.append(brier_score_loss(y.iloc[va], p))

    tprs = np.array(tprs)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0.0
    mean_tpr[-1] = 1.0

    # 真实 95% CI（2.5%–97.5% 分位数）
    tpr_lower = np.clip(np.percentile(tprs, 2.5, axis=0), 0.0, 1.0)
    tpr_upper = np.clip(np.percentile(tprs, 97.5, axis=0), 0.0, 1.0)

    oof_prob_avg = oof_accum / oof_counts
    oof_auc = float(roc_auc_score(y, oof_prob_avg))
    oof_brier = float(brier_score_loss(y, oof_prob_avg))

    results[name] = {
        "mean_tpr": mean_tpr,
        "tpr_lower": tpr_lower,
        "tpr_upper": tpr_upper,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "auc_ci_lo": float(np.percentile(aucs, 2.5)),
        "auc_ci_hi": float(np.percentile(aucs, 97.5)),
        "mean_brier": float(np.mean(briers)),
        "std_brier": float(np.std(briers)),
        "oof_prob_avg": oof_prob_avg,
        "oof_auc": oof_auc,
        "oof_brier": oof_brier,
        "color": lancet_palette.get(name, "#333333"),
    }

sorted_models = sorted(results.items(), key=lambda item: item[1]["mean_auc"], reverse=True)

# 同步执行 RF vs. LR 配对 DeLong 与配对 Bootstrap 检验（对应 Table 4A）
rf_oof = results["Random Forest"]["oof_prob_avg"]
lr_oof = results["Logistic Regression"]["oof_prob_avg"]
delta_auc, p_delong = delong_paired_test(y.values, rf_oof, lr_oof)
ci_lo, ci_hi, p_boot = paired_bootstrap_delta_auc(y.values, rf_oof, lr_oof, n_boot=N_BOOTSTRAPS, seed=SEED)
print(
    f"\n[Table 4A Paired Check | 10x5 Averaged OOF, N=426] "
    f"RF AUROC = {results['Random Forest']['oof_auc']:.3f} vs. LR AUROC = {results['Logistic Regression']['oof_auc']:.3f} | "
    f"ΔAUROC = {delta_auc:+.3f} (95% CI: {ci_lo:+.3f} to {ci_hi:+.3f}) | "
    f"DeLong P = {p_delong:.3f} | Paired Bootstrap P = {p_boot:.3f}"
)

# ==============================================================================
# 7. 图形绘制（The Lancet 视觉规范 — 已彻底删除 "p < 0.001" 标签）
# ==============================================================================
fig, ax = plt.subplots(figsize=(6.4, 5.8))
ax.set_axisbelow(True)
ax.grid(True, linestyle="--", linewidth=0.7, color="#B0B0B0", alpha=0.7)

# 对角参考线
ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.2, label="Chance level")

for idx, (name, res) in enumerate(sorted_models):
    is_best = (idx == 0)
    lw = 2.2 if is_best else 1.6

    # 关键修订（审稿人问题 6）：彻底删除 ", p < 0.001"，仅规范报告 Mean ± SD AUROC
    label = f"{name} (AUROC = {res['mean_auc']:.3f} ± {res['std_auc']:.3f})"
    ax.plot(mean_fpr, res["mean_tpr"], color=res["color"], lw=lw, label=label, zorder=10 - idx)

    if is_best:
        ax.fill_between(
            mean_fpr, res["tpr_lower"], res["tpr_upper"],
            color=res["color"], alpha=0.18,
            label=f"{name} 95% Confidence Interval", zorder=1
        )

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.0])
ax.set_xlabel("1 – Specificity (False Positive Rate)", labelpad=8)
ax.set_ylabel("Sensitivity (True Positive Rate)", labelpad=8)

for spine in ["left", "bottom"]:
    ax.spines[spine].set_linewidth(1.0)
    ax.spines[spine].set_color("#222222")

ax.tick_params(direction="out", length=4, width=1.0, colors="#222222")
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D0D0", framealpha=0.95)

plt.tight_layout()

# ==============================================================================
# 8. 多格式高清导出与汇总表保存（不含无效的 AUROC > 0.50 p 值列）
# ==============================================================================
fig.savefig(OUT_FIG_DIR / "Figure_2_repeated_5fold_CV_ROC_Lancet.jpg", dpi=1000, bbox_inches="tight", pil_kwargs={"quality": 100, "subsampling": 0})
fig.savefig(OUT_FIG_DIR / "Figure_2_repeated_5fold_CV_ROC_Lancet.png", dpi=1000, bbox_inches="tight")
fig.savefig(OUT_FIG_DIR / "Figure_2_repeated_5fold_CV_ROC_Lancet.pdf", bbox_inches="tight")
plt.close(fig)

summary_table = [
    {
        "Model": name,
        "Mean_Fold_AUROC": f"{res['mean_auc']:.3f}",
        "SD_Fold_AUROC": f"{res['std_auc']:.3f}",
        "Fold_AUROC_95CI": f"[{res['auc_ci_lo']:.3f}–{res['auc_ci_hi']:.3f}]",
        "Averaged_OOF_AUROC": f"{res['oof_auc']:.3f}",
        "Averaged_OOF_Brier": f"{res['oof_brier']:.3f}",
        "Mean_Fold_Brier": f"{res['mean_brier']:.3f} ± {res['std_brier']:.3f}",
    }
    for name, res in sorted_models
]
pd.DataFrame(summary_table).to_csv(
    OUT_TAB_DIR / "Table_repeated_10x5_CV_AUC_N426.csv", index=False, encoding="utf-8-sig"
)

print("[OK] 修订版 Figure 2（已移除 p < 0.001 标签 + 同步输出 Table 4A 配对检验）已保存至:", OUT_FIG_DIR)