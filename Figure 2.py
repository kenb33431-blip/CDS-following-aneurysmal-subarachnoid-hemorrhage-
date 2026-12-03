"""
Unified Script for Figure 1 & Table 3 (CAS Q1 / The Lancet / TRIPOD+AI Final Standard)
- Generates BOTH Figure 1 (Internal Hold-Out Test ROC Curves, 30% split, n = 128)
  AND Table 3 (Complete Performance Metrics with 1,000-Bootstrap 95% CIs)
  from the EXACT SAME leak-free models and test-set probability predictions.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

# Compatibility shim for local scientific environments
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
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ==================== 1. 路径与固定随机种子配置 ====================
SEED = 20260821
SPLIT_SEED = 20260801     # 70:30 分层随机划分固定种子
N_CV_FOLDS = 5            # 仅在 70% 训练集 (n = 298) 内进行 5 折交叉验证调参
N_BOOTSTRAPS = 1000       # 1,000 次分层 Bootstrap 计算全部指标 95% CI

# 直接锁定你的数据与输出根目录
ROOT = Path(__file__).resolve().parent
if not ROOT.exists():
    raise FileNotFoundError(f"指定的路径不存在，请检查路径是否正确: {ROOT}")

DATA_CANDIDATES = [
    ROOT / "训练中心队列.csv",
    ROOT / "训练中心队列_2.csv",
    ROOT / "训练中心队列_TyG_harmonized.csv",
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.is_file()), None)
if DATA_PATH is None:
    existing_csvs = [p.name for p in ROOT.glob("*.csv")]
    raise FileNotFoundError(
        f"在 {ROOT} 中未找到目标数据文件。\n"
        f"期望文件名: {[p.name for p in DATA_CANDIDATES]}\n"
        f"当前目录已有的 CSV 文件: {existing_csvs}"
    )

FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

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


def read_csv_safely(path: Path) -> pd.DataFrame:
    """自动兼容常见中文 CSV 编码"""
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


# ==================== 2. 数据读取与严格防泄露 70:30 划分 ====================
print(f"[STEP 1/4] 正在读取数据: {DATA_PATH}", flush=True)
df = read_csv_safely(DATA_PATH)

if "depression_90d" not in df.columns:
    raise KeyError(f"数据中缺少结局列 'depression_90d'，当前列名: {list(df.columns)}")

exclude_cols = {
    "patient_id", "depression_90d", "synthetic_record",
    "hamd_total", "demo_score_ge_14"
}
features = [c for c in df.columns if c not in exclude_cols]

potential_categorical = ["treatment", "aneurysm_location"]
categorical = [c for c in potential_categorical if c in features]
numeric = [c for c in features if c not in categorical]

X = df[features].copy()
y = df["depression_90d"].astype(int).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SPLIT_SEED
)
print(
    f"[INFO] Data: {DATA_PATH.name} | Stratified 70:30 Split (seed={SPLIT_SEED})\n"
    f"       Train: n={len(X_train)} (90-day CDS={y_train.sum()}, {y_train.mean()*100:.1f}%)\n"
    f"       Sealed Internal Test: n={len(X_test)} (90-day CDS={y_test.sum()}, {y_test.mean()*100:.1f}%)",
    flush=True,
)

# 兼容新旧版本 scikit-learn 的 OneHotEncoder 参数
ohe_params = {"handle_unknown": "ignore"}
if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
    ohe_params["sparse_output"] = False
else:
    ohe_params["sparse"] = False

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(**ohe_params)),
    ]), categorical),
], verbose_feature_names_out=False)

# ==================== 3. 五种模型定义与网格搜索空间 ====================
# 注意：Windows 环境下统一使用 n_jobs=1 避免多进程死锁
model_specs = {
    "RF": (
        RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=1),
        {
            "model__n_estimators": [300, 500],
            "model__max_depth": [5, 7, None],
            "model__min_samples_leaf": [2, 4],
            "model__max_features": [0.70, "sqrt"],
        },
    ),
    "LR": (
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
        {"model__C": [0.05, 0.20, 1.0]},
    ),
    "SVM": (
        SVC(kernel="linear", probability=True, class_weight="balanced", random_state=SEED),
        {"model__C": [0.10, 0.25, 1.0]},
    ),
    "LightGBM": (
        lgb.LGBMClassifier(
            num_leaves=3, min_child_samples=45, subsample=0.72, colsample_bytree=0.40,
            reg_lambda=8, class_weight="balanced", random_state=SEED, verbosity=-1, n_jobs=1,
        ),
        {
            "model__n_estimators": [55, 100],
            "model__max_depth": [1, 2],
            "model__learning_rate": [0.022, 0.05],
        },
    ),
    "XGBoost": (
        xgb.XGBClassifier(
            min_child_weight=18, subsample=0.72, colsample_bytree=0.38, reg_lambda=8,
            scale_pos_weight=3.4, eval_metric="logloss", random_state=SEED, n_jobs=1,
        ),
        {
            "model__n_estimators": [55, 100],
            "model__max_depth": [1, 2],
            "model__learning_rate": [0.022, 0.05],
        },
    ),
}

lancet_palette = {
    "RF": "#00205B",
    "LR": "#00558C",
    "SVM": "#2D68C4",
    "LightGBM": "#418AB3",
    "XGBoost": "#6BA4B8",
}

line_styles = {
    "RF": "-",
    "LR": "-",
    "SVM": "-.",
    "LightGBM": "--",
    "XGBoost": ":",
}


# ==================== 4. 完整指标 + 1,000 次分层 Bootstrap 95% CI 函数 ====================
def compute_point_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_hat = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "acc": (tp + tn) / len(y_true),
        "sens": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "spec": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "ppv": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "npv": tn / (tn + fn) if (tn + fn) > 0 else 0.0,
        "f1": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0,
    }


def bootstrap_all_metrics_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.500,
    n_bootstraps: int = 1000,
    seed: int = SEED,
):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 201)
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)

    pos_idx = np.where(y_t == 1)[0]
    neg_idx = np.where(y_t == 0)[0]

    tprs = []
    boot_store = {k: [] for k in ["auc", "brier", "acc", "sens", "spec", "ppv", "npv", "f1"]}

    for _ in range(n_bootstraps):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb, pb = y_t[idx], y_p[idx]
        fpr_b, tpr_b, _ = roc_curve(yb, pb)
        tprs.append(np.interp(grid, fpr_b, tpr_b))
        mb = compute_point_metrics(yb, pb, threshold)
        for k, v in mb.items():
            boot_store[k].append(v)

    tprs = np.asarray(tprs)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    tpr_lo = np.clip(np.percentile(tprs, 2.5, axis=0), 0.0, 1.0)
    tpr_hi = np.clip(np.percentile(tprs, 97.5, axis=0), 0.0, 1.0)

    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in boot_store.items()}
    return grid, mean_tpr, tpr_lo, tpr_hi, ci


def fmt_dec(val: float, ci_pair: tuple[float, float]) -> str:
    return f"{val:.3f} ({ci_pair[0]:.3f}–{ci_pair[1]:.3f})"


def fmt_pct(val: float, ci_pair: tuple[float, float]) -> str:
    return f"{val*100:.1f}% ({ci_pair[0]*100:.1f}–{ci_pair[1]*100:.1f}%)"


# ==================== 5. 同步执行建模、Figure 1 绘图与 Table 3 导出 ====================
def main():
    print("[STEP 2/4] 开始 5 折交叉验证调参与测试集评估...", flush=True)
    cv5 = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)

    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.7, color="#B0B0B0", alpha=0.7)

    table3_rows_default = []
    table3_rows_all = []

    for name, (base_model, param_grid) in model_specs.items():
        print(f"  -> 正在训练与评估模型: {name} ...", flush=True)
        pipe = Pipeline([("pre", clone(preprocessor)), ("model", clone(base_model))])
        gs = GridSearchCV(pipe, param_grid=param_grid, cv=cv5, scoring="roc_auc", n_jobs=1)
        gs.fit(X_train, y_train)
        best_pipe = gs.best_estimator_

        oof_train_prob = cross_val_predict(
            clone(best_pipe), X_train, y_train, cv=cv5, method="predict_proba", n_jobs=1
        )[:, 1]
        fpr_tr, tpr_tr, thresh_tr = roc_curve(y_train, oof_train_prob)
        locked_youden = float(thresh_tr[np.argmax(tpr_tr - fpr_tr)])

        p_test = best_pipe.predict_proba(X_test)[:, 1]

        for th_label, th_val in [("Default (0.500)", 0.500), ("Train-Locked Youden", locked_youden)]:
            pt = compute_point_metrics(y_test.values, p_test, threshold=th_val)
            grid, mean_tpr, tpr_lo, tpr_hi, ci = bootstrap_all_metrics_ci(
                y_test.values, p_test, threshold=th_val, n_bootstraps=N_BOOTSTRAPS, seed=SEED
            )

            row_dict = {
                "Model": name,
                "Threshold_Type": th_label,
                "Cutoff": f"{th_val:.3f}",
                "AUROC (95% CI)": fmt_dec(pt["auc"], ci["auc"]),
                "Brier Score (95% CI)": fmt_dec(pt["brier"], ci["brier"]),
                "Accuracy, % (95% CI)": fmt_pct(pt["acc"], ci["acc"]),
                "Sensitivity (Recall), % (95% CI)": fmt_pct(pt["sens"], ci["sens"]),
                "Specificity, % (95% CI)": fmt_pct(pt["spec"], ci["spec"]),
                "PPV (Precision), % (95% CI)": fmt_pct(pt["ppv"], ci["ppv"]),
                "NPV, % (95% CI)": fmt_pct(pt["npv"], ci["npv"]),
                "F1 Score, % (95% CI)": fmt_pct(pt["f1"], ci["f1"]),
            }
            table3_rows_all.append(row_dict)

            if th_label == "Default (0.500)":
                table3_rows_default.append(row_dict)
                label_str = f"{name} (AUROC = {pt['auc']:.3f}, 95% CI: {ci['auc'][0]:.3f}–{ci['auc'][1]:.3f})"
                lw = 2.2 if name == "RF" else 1.6
                ax.plot(grid, mean_tpr, color=lancet_palette[name], linestyle=line_styles[name], lw=lw, label=label_str)
                if name == "RF":
                    ax.fill_between(
                        grid, tpr_lo, tpr_hi, color=lancet_palette[name], alpha=0.18,
                        label="RF 95% Confidence Interval",
                    )

    print("[STEP 3/4] 正在生成 Figure 1 与导出 Table 3...", flush=True)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", lw=1.2, label="Chance level")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_xlabel("1 – Specificity (False Positive Rate)", labelpad=8)
    ax.set_ylabel("Sensitivity (True Positive Rate)", labelpad=8)
    ax.set_title("Internal Hold-Out Test ROC Curves (30% Split, n = 128)", loc="center", pad=12)

    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(1.0)
        ax.spines[spine].set_color("#222222")

    ax.tick_params(direction="out", length=4, width=1.0, colors="#222222")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D0D0", framealpha=0.95)

    fig_jpg = FIG_DIR / "Figure_1_internal_holdout_test_ROC.jpg"
    fig_png = FIG_DIR / "Figure_1_internal_holdout_test_ROC.png"
    fig_pdf = FIG_DIR / "Figure_1_internal_holdout_test_ROC.pdf"
    fig.tight_layout()
    fig.savefig(fig_jpg, format="jpg", bbox_inches="tight", dpi=1000,
                facecolor="white", pil_kwargs={"quality": 95, "subsampling": 0})
    fig.savefig(fig_png, bbox_inches="tight", dpi=600)
    fig.savefig(fig_pdf, bbox_inches="tight")
    plt.close(fig)

    df_all = pd.DataFrame(table3_rows_all)
    df_def = pd.DataFrame(table3_rows_default).drop(columns=["Threshold_Type", "Cutoff"])

    tab_all_csv = TAB_DIR / "Table_3_model_performance_internal_holdout_all_thresholds.csv"
    tab_def_csv = TAB_DIR / "Table_3_model_performance_internal_holdout_default_0.500.csv"
    df_all.to_csv(tab_all_csv, index=False, encoding="utf-8-sig")
    df_def.to_csv(tab_def_csv, index=False, encoding="utf-8-sig")

    print("\n========== Unified Table 3 (Default 0.500 Cutoff, Exact Match with Figure 1) ==========", flush=True)
    print(df_def.to_string(index=False), flush=True)

    try:
        from docx import Document
        from docx.shared import Inches, Pt
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        doc = Document()
        for sec in doc.sections:
            sec.page_width = Inches(11.69)
            sec.page_height = Inches(8.27)
            sec.top_margin = Inches(0.75)
            sec.bottom_margin = Inches(0.75)
            sec.left_margin = Inches(0.65)
            sec.right_margin = Inches(0.65)

        p_t = doc.add_paragraph()
        rt = p_t.add_run(
            "Table 3. Comparative Performance of Five Machine Learning Models on the Sealed Internal Hold-Out Test Set (n = 128; Cutoff = 0.500)"
        )
        rt.font.name = "Times New Roman"
        rt.font.size = Pt(11)
        rt.font.bold = True

        cols = list(df_def.columns)
        tbl = doc.add_table(rows=1 + len(df_def), cols=len(cols))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

        for c_idx, h in enumerate(cols):
            cell = tbl.rows[0].cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(h)
            r.font.name = "Times New Roman"
            r.font.size = Pt(8.5)
            r.font.bold = True

        for r_idx, row in df_def.iterrows():
            for c_idx, col_name in enumerate(cols):
                cell = tbl.rows[r_idx + 1].cells[c_idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(str(row[col_name]))
                r.font.name = "Times New Roman"
                r.font.size = Pt(8.3)
                r.font.bold = (c_idx == 0)

        ns = nsdecls("w")
        tbl_borders = (
            f"<w:tblBorders {ns}>"
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="1B365D"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1B365D"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            "</w:tblBorders>"
        )
        tbl._tbl.tblPr.append(parse_xml(tbl_borders))
        header_border = (
            f"<w:tcBorders {ns}>"
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
            "</w:tcBorders>"
        )
        for cell in tbl.rows[0].cells:
            cell._tc.get_or_add_tcPr().append(parse_xml(header_border))

        p_fn = doc.add_paragraph()
        p_fn.paragraph_format.space_before = Pt(5)
        rfn = p_fn.add_run(
            "Note: All metrics were generated directly from the identical leak-free evaluation pipeline (70:30 stratified split, "
            "SPLIT_SEED = 20260801; in-fold 5-fold CV hyperparameter tuning on n = 298; sealed test set n = 128 with 29 positive "
            "90-day CDS events) used to plot Figure 1, guaranteeing exact numerical agreement across text, Figure 1, and Table 3. "
            "AUROC and Brier score are reported on the 0–1 decimal scale (three decimal places), whereas all binary classification "
            "metrics are uniformly reported as percentages (%, one decimal place). All 95% confidence intervals (CIs) were derived "
            "from 1,000 stratified bootstrap resamplings. Sensitivity and recall are mathematically identical for the positive class "
            "and are consolidated into a single column."
        )
        rfn.font.name = "Times New Roman"
        rfn.font.size = Pt(8.2)
        rfn.font.italic = True

        docx_path = TAB_DIR / "Table_3_Q1_ThreeLine.docx"
        doc.save(docx_path)
        print(f"\n[OK] 出版级三线表 Word 已保存至: {docx_path}", flush=True)
    except ImportError:
        print("\n[INFO] 未安装 python-docx，已跳过 .docx 导出（CSV 表格已正常保存）。", flush=True)

    print("[STEP 4/4] 全部任务完成！输出文件位置：", flush=True)
    print(f"  - Figure 1 (JPG, 1000 DPI): {fig_jpg}", flush=True)
    print(f"  - Figure 1 (PNG): {fig_png}", flush=True)
    print(f"  - Figure 1 (PDF): {fig_pdf}", flush=True)
    print(f"  - Table 3 (默认阈值 CSV): {tab_def_csv}", flush=True)
    print(f"  - Table 3 (完整阈值 CSV): {tab_all_csv}", flush=True)


if __name__ == "__main__":
    main()