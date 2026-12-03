"""
Figure 5 / 6 Publication-Ready Static Risk-Screening Calculator Mockup (CAS Q1 / TRIPOD+AI)
Style: Refined Web-based clinical calculator UI layout (enhanced readability & hierarchy)
Content: Locked 6-Variable Random Forest + Exact Probability-Scale TreeSHAP + Reviewer Comment 12 Compliance
Output: 1000 DPI JPG + Vector PDF
"""

from __future__ import annotations

# ==============================================================================
# 0. COMPATIBILITY PATCH FOR packaging.version.InvalidVersion ('2.9.0.post0')
# ==============================================================================
try:
    import re
    import packaging.version as _pv
    _orig_parse = _pv.parse

    def _safe_parse(version_str: str):
        try:
            return _orig_parse(version_str)
        except _pv.InvalidVersion:
            cleaned = re.sub(r"\.post\d+", "", str(version_str).strip())
            return _orig_parse(cleaned)

    _pv.parse = _safe_parse
except Exception:
    pass

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # Avoid PIL pixel limit warning at 1000 DPI
except Exception:
    pass

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from sklearn.ensemble import RandomForestClassifier

# Try importing shap; if Numba/NumPy version mismatch occurs, fall back to built-in exact TreeSHAP
try:
    import shap
    _HAS_SHAP = True
except Exception:
    _HAS_SHAP = False

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. PATHS, LOCKED HYPERPARAMETERS & TARGET SYNTHETIC PROBABILITY (~90%)
# ==============================================================================
WORK_DIR = Path(r"C:\Users\HW\Desktop\11.18波哥\需要修改\Figure 5\新修改")
SCRIPT_DIR = Path(__file__).resolve().parent

DATA_CANDIDATES = [
    WORK_DIR / "训练中心队列_TyG_harmonized.csv",
    WORK_DIR / "训练中心队列.csv",
    SCRIPT_DIR / "训练中心队列_TyG_harmonized.csv",
    SCRIPT_DIR / "训练中心队列.csv",
]

OUT_JPG = WORK_DIR / "Figure5_Risk_Calculator_Q1_1000dpi.jpg"
OUT_PDF = WORK_DIR / "Figure5_Risk_Calculator_Q1.pdf"

SEED = 42
LOCKED_YOUDEN_CUTOFF = 0.328   # Center 1 OOF-locked Youden cutoff
BENCHMARK_CUTOFF = 0.500       # Conventional high-specificity benchmark
TARGET_SYNTHETIC_PROB = 0.90   # Target probability (~90%) for hypothetical high-risk illustration

LOCKED_RF_PARAMS = dict(
    n_estimators=500,
    max_depth=7,
    min_samples_leaf=4,
    max_features=0.70,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=-1,
)

MODEL_COLS = [
    "SII",
    "NAR",
    "TyG_index",
    "Hunt_Hess_grade",
    "modified_Fisher_scale",
    "loc_nonACom",
    "loc_ACom",
]

DISPLAY_LABELS = [
    "Admission SII (×10⁹/L)",
    "Admission NAR (×10⁹/g)",
    "Acute-Phase TyG-Like Index",
    "Admission Hunt–Hess Grade (I–V)",
    "Modified Fisher Scale (I–IV)",
    "Ruptured Aneurysm Location (3-Cat)",
]


# ==============================================================================
# 2. BUILT-IN EXACT TREESHAP (LUNDBERG ET AL. 2020, ALGORITHM 2: PATH-DEPENDENT)
#    Mathematically identical to shap.TreeExplainer(..., model_output="raw")
# ==============================================================================
def _extend_path(path, p_z: float, p_o: float, p_i: int):
    l = len(path)
    new_path = [[el[0], el[1], el[2], el[3]] for el in path]
    new_path.append([p_i, p_z, p_o, 1.0 if l == 0 else 0.0])
    for i in range(l - 1, -1, -1):
        new_path[i + 1][3] += p_o * new_path[i][3] * (i + 1) / (l + 1)
        new_path[i][3] = p_z * new_path[i][3] * (l - i) / (l + 1)
    return new_path


def _unwind_path(path, idx: int):
    l = len(path) - 1
    n = path[l][3]
    z_i = path[idx][1]
    o_i = path[idx][2]
    out = [[el[0], el[1], el[2], 0.0] for k, el in enumerate(path) if k != idx]

    if o_i != 0.0:
        for j in range(l - 1, -1, -1):
            t = path[j][3]
            w_j = n * (l + 1) / ((j + 1) * o_i)
            out[j][3] = w_j
            n = t - w_j * z_i * (l - j) / (l + 1)
    else:
        for j in range(l - 1, -1, -1):
            out[j][3] = (path[j][3] * (l + 1)) / (z_i * (l - j))
    return out


def _exact_tree_shap_single_tree(tree, x_vec: np.ndarray, n_features: int):
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    node_weights = tree.weighted_n_node_samples
    values = tree.value

    phi = np.zeros(n_features, dtype=np.float64)

    def recurse(node: int, path, p_z: float, p_o: float, p_i: int):
        m = _extend_path(path, p_z, p_o, p_i)
        if children_left[node] == -1:
            v = float(values[node, 0, 1] / np.sum(values[node, 0]))
            for i in range(1, len(m)):
                unwound = _unwind_path(m, i)
                w_sum = sum(el[3] for el in unwound)
                phi[m[i][0]] += w_sum * (m[i][2] - m[i][1]) * v
        else:
            d = int(feature[node])
            if x_vec[d] <= threshold[node]:
                h, c = int(children_left[node]), int(children_right[node])
            else:
                h, c = int(children_right[node]), int(children_left[node])

            i_z, i_o = 1.0, 1.0
            for k in range(1, len(m)):
                if m[k][0] == d:
                    i_z, i_o = m[k][1], m[k][2]
                    m = _unwind_path(m, k)
                    break

            r_j = float(node_weights[node])
            r_h = float(node_weights[h])
            r_c = float(node_weights[c])
            recurse(h, m, i_z * r_h / r_j, i_o, d)
            recurse(c, m, i_z * r_c / r_j, 0.0, d)

    recurse(0, [], 1.0, 1.0, -1)
    base_val = float(values[0, 0, 1] / np.sum(values[0, 0]))
    return phi, base_val


def exact_rf_treeshap_fallback(rf: RandomForestClassifier, x_row: pd.DataFrame):
    x_vec = x_row.iloc[0].to_numpy(dtype=np.float64)
    n_features = len(x_vec)
    phi_total = np.zeros(n_features, dtype=np.float64)
    base_total = 0.0
    n_trees = len(rf.estimators_)

    for est in rf.estimators_:
        phi_t, base_t = _exact_tree_shap_single_tree(est.tree_, x_vec, n_features)
        phi_total += phi_t
        base_total += base_t

    return phi_total / n_trees, base_total / n_trees


# ==============================================================================
# 3. DATA LOADING, MODEL REFITTING & SYNTHETIC HIGH-RISK CASE SELECTION (~90%)
# ==============================================================================
def load_and_prepare_center1_data() -> pd.DataFrame:
    data_path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(
            f"未找到数据文件。请将 '训练中心队列_TyG_harmonized.csv' 或 '训练中心队列.csv' 放置在:\n{WORK_DIR}"
        )

    df = pd.read_csv(data_path)
    tg_col = next((c for c in ["TG", "triglycerides", "Triglycerides"] if c in df.columns), None)
    glu_col = next((c for c in ["Glucose", "glucose", "FBG", "BG"] if c in df.columns), None)
    tyg_col = "TyG index" if "TyG index" in df.columns else ("TyG_index" if "TyG_index" in df.columns else None)

    if data_path.name == "训练中心队列.csv" and tg_col and glu_col:
        tg_mg = pd.to_numeric(df[tg_col], errors="coerce") * 88.57
        glu_mg = pd.to_numeric(df[glu_col], errors="coerce") * 18.018
        df["TyG_harmonized"] = np.log((tg_mg * glu_mg) / 2.0)
    elif tyg_col is not None:
        df["TyG_harmonized"] = pd.to_numeric(df[tyg_col], errors="coerce")
    else:
        raise KeyError("数据集中缺少 'TyG index' 或原始 TG/Glucose 列。")

    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({
        "SII": pd.to_numeric(df["SII"], errors="coerce"),
        "NAR": pd.to_numeric(df["NAR"], errors="coerce"),
        "TyG_index": pd.to_numeric(df["TyG_harmonized"], errors="coerce"),
        "Hunt_Hess_grade": pd.to_numeric(df["Hunt_Hess_grade"], errors="coerce"),
        "modified_Fisher_scale": pd.to_numeric(df["modified_Fisher_scale"], errors="coerce"),
        "loc_nonACom": (pd.to_numeric(df["aneurysm_location_risk"], errors="coerce") == 1).astype(float),
        "loc_ACom": (pd.to_numeric(df["aneurysm_location_risk"], errors="coerce") == 2).astype(float),
    })
    return X.fillna(X.median(numeric_only=True))


def select_high_risk_synthetic_case(rf: RandomForestClassifier, target_prob: float = 0.90) -> dict:
    """
    Search a clean, rounded grid of hypothetical high-risk clinical profiles
    and pick the one whose exact RF predicted probability is closest to target_prob (~90%).
    """
    rows = []
    meta = []
    for sii in [1800.0, 2100.0, 2400.0, 2800.0, 3200.0, 3600.0]:
        for nar in [0.28, 0.34, 0.40, 0.48, 0.56]:
            for tyg in [9.20, 9.50, 9.80, 10.20]:
                for hh in [3, 4]:
                    for mfs in [3, 4]:
                        for loc in [2, 1]:  # 2: ACom, 1: Non-ACom anterior
                            rows.append({
                                "SII": sii,
                                "NAR": nar,
                                "TyG_index": tyg,
                                "Hunt_Hess_grade": float(hh),
                                "modified_Fisher_scale": float(mfs),
                                "loc_nonACom": 1.0 if loc == 1 else 0.0,
                                "loc_ACom": 1.0 if loc == 2 else 0.0,
                            })
                            meta.append({
                                "SII": sii,
                                "NAR": nar,
                                "TyG_index": tyg,
                                "Hunt_Hess_grade": hh,
                                "modified_Fisher_scale": mfs,
                                "aneurysm_loc": loc,
                            })

    grid_df = pd.DataFrame(rows)[MODEL_COLS]
    probs = rf.predict_proba(grid_df)[:, 1]
    best_idx = int(np.argmin(np.abs(probs - target_prob)))
    return meta[best_idx]


def fit_model_and_explain():
    df = load_and_prepare_center1_data()
    X_dev = build_feature_matrix(df)
    y_dev = df["depression_90d"].astype(int).values

    rf = RandomForestClassifier(**LOCKED_RF_PARAMS)
    rf.fit(X_dev, y_dev)

    case = select_high_risk_synthetic_case(rf, target_prob=TARGET_SYNTHETIC_PROB)

    loc_code = int(case["aneurysm_loc"])
    x_row = pd.DataFrame([{
        "SII": float(case["SII"]),
        "NAR": float(case["NAR"]),
        "TyG_index": float(case["TyG_index"]),
        "Hunt_Hess_grade": float(case["Hunt_Hess_grade"]),
        "modified_Fisher_scale": float(case["modified_Fisher_scale"]),
        "loc_nonACom": 1.0 if loc_code == 1 else 0.0,
        "loc_ACom": 1.0 if loc_code == 2 else 0.0,
    }])[MODEL_COLS]

    pred_prob = float(rf.predict_proba(x_row)[0, 1])

    if _HAS_SHAP:
        explainer = shap.TreeExplainer(
            rf,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )
        ev = explainer.expected_value
        base_prob = float(ev[1]) if isinstance(ev, (list, np.ndarray)) and np.ndim(ev) > 0 else float(ev)
        sv = explainer.shap_values(x_row)
        if isinstance(sv, list):
            arr = np.asarray(sv[1])[0]
        elif np.ndim(sv) == 3:
            arr = np.asarray(sv)[0, :, 1]
        else:
            arr = np.asarray(sv)[0]
    else:
        print("[INFO] 检测到 shap/Numba 与 NumPy 2.5 版本冲突，已自动启用内置精确 TreeSHAP 引擎。")
        arr, base_prob = exact_rf_treeshap_fallback(rf, x_row)

    shap_6 = np.array([arr[0], arr[1], arr[2], arr[3], arr[4], arr[5] + arr[6]], dtype=float)
    return case, pred_prob, base_prob, shap_6


# ==============================================================================
# 4. REFINED UI DRAWING HELPERS
# ==============================================================================
def draw_card(ax, x, y, w, h, facecolor="#FFFFFF", edgecolor="#DCE4EE", lw=1.0, radius=0.010, shadow=True):
    if shadow:
        for dx, dy, alpha in [(0.0022, -0.0032, 0.045), (0.0012, -0.0018, 0.055)]:
            sh = FancyBboxPatch(
                (x + dx, y + dy), w, h,
                boxstyle=f"round,pad=0.0,rounding_size={radius}",
                facecolor="#0F172A", edgecolor="none", alpha=alpha,
                transform=ax.transAxes, zorder=1
            )
            ax.add_patch(sh)

    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        transform=ax.transAxes, zorder=2
    )
    ax.add_patch(box)


def draw_warning_icon(ax, cx, cy, size=0.015):
    dx = size
    dy = size * 1.52
    tri = Polygon(
        [(cx, cy + dy * 0.62), (cx - dx, cy - dy * 0.48), (cx + dx, cy - dy * 0.48)],
        closed=True, facecolor="#DC2626", edgecolor="#991B1B", linewidth=1.0,
        transform=ax.transAxes, zorder=4
    )
    ax.add_patch(tri)
    ax.text(
        cx, cy + dy * 0.02, "!",
        fontsize=11.5, fontweight="bold", color="#FFFFFF",
        va="center", ha="center", transform=ax.transAxes, zorder=5
    )


def draw_rich_line(ax, fig, x, y, segments, fontsize=7.9, default_color="#334155"):
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)
    curr_x = x
    for text_str, is_bold, seg_color in segments:
        t = ax.text(
            curr_x, y, text_str,
            fontsize=fontsize,
            fontweight=("bold" if is_bold else "normal"),
            color=(seg_color if seg_color else default_color),
            va="top", ha="left", transform=ax.transAxes, zorder=3
        )
        bb = t.get_window_extent(renderer=renderer)
        curr_x += bb.width / ax_bbox.width


def draw_slider_card(ax, x, y, w, h, title, val, vmin, vmax, val_fmt="{:.0f}", min_str=None, max_str=None):
    draw_card(ax, x, y, w, h, shadow=True)
    ax.text(
        x + 0.013, y + h - 0.013, title,
        fontsize=9.3, fontweight="bold", color="#0F172A",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    tx0 = x + 0.016
    tx1 = x + w - 0.016
    ty = y + h * 0.38
    frac = np.clip((val - vmin) / (vmax - vmin), 0.0, 1.0)
    tx_val = tx0 + frac * (tx1 - tx0)

    ax.plot([tx0, tx1], [ty, ty], color="#CBD5E1", lw=4.2, solid_capstyle="round", transform=ax.transAxes, zorder=3)
    ax.plot([tx0, tx_val], [ty, ty], color="#1D6FA5", lw=4.2, solid_capstyle="round", transform=ax.transAxes, zorder=4)
    ax.scatter([tx_val], [ty], s=76, facecolor="#1D6FA5", edgecolor="#FFFFFF", linewidth=1.6, transform=ax.transAxes, zorder=5)

    badge_x = np.clip(tx_val, tx0 + 0.024, tx1 - 0.024)
    badge_text = val_fmt.format(val)
    ax.text(
        badge_x, ty + 0.017, f" {badge_text} ",
        fontsize=8.6, fontweight="bold", color="#FFFFFF",
        va="bottom", ha="center", transform=ax.transAxes, zorder=6,
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.22", facecolor="#1D6FA5", edgecolor="none")
    )

    min_lbl = min_str if min_str is not None else f"Min: {val_fmt.format(vmin)}"
    max_lbl = max_str if max_str is not None else f"Max: {val_fmt.format(vmax)}"
    ax.text(tx0, y + 0.010, min_lbl, fontsize=7.8, fontweight="medium", color="#64748B", va="bottom", ha="left", transform=ax.transAxes, zorder=3)
    ax.text(tx1, y + 0.010, max_lbl, fontsize=7.8, fontweight="medium", color="#64748B", va="bottom", ha="right", transform=ax.transAxes, zorder=3)


def draw_radio_card(ax, x, y, w, h, title, options, selected_idx):
    draw_card(ax, x, y, w, h, shadow=True)
    ax.text(
        x + 0.013, y + h - 0.013, title,
        fontsize=9.3, fontweight="bold", color="#0F172A",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    positions = [
        (x + 0.022, y + h * 0.45),
        (x + 0.168, y + h * 0.45),
        (x + 0.022, y + h * 0.17),
    ]
    for idx, (label, (rx, ry)) in enumerate(zip(options, positions)):
        is_sel = (idx == selected_idx)
        outer_c = "#1D6FA5" if is_sel else "#94A3B8"
        ax.scatter([rx], [ry], s=68, facecolor="#FFFFFF", edgecolor=outer_c, linewidth=1.6, transform=ax.transAxes, zorder=4)
        if is_sel:
            ax.scatter([rx], [ry], s=24, facecolor="#1D6FA5", edgecolor="none", transform=ax.transAxes, zorder=5)
        ax.text(
            rx + 0.012, ry, label,
            fontsize=8.2, fontweight=("bold" if is_sel else "normal"),
            color=("#0F172A" if is_sel else "#475569"),
            va="center", ha="left", transform=ax.transAxes, zorder=4
        )


# ==============================================================================
# 5. MAIN FIGURE RENDERING
# ==============================================================================
def render_figure():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    synthetic_case, pred_prob, base_prob, shap_vals = fit_model_and_explain()

    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16.5, 10.2), dpi=300, facecolor="#F3F6FA")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F3F6FA")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # --------------------------------------------------------------------------
    # A. TOP NAVY HEADER BANNER
    # --------------------------------------------------------------------------
    header_box = FancyBboxPatch(
        (0.0, 0.932), 1.0, 0.068,
        boxstyle="square,pad=0.0", facecolor="#0F3460", edgecolor="none",
        transform=ax.transAxes, zorder=2
    )
    ax.add_patch(header_box)
    ax.text(
        0.020, 0.966,
        "Exploratory Risk-Screening Calculator for 90-Day Clinically Significant Depressive Symptoms (90-Day CDS) After aSAH",
        fontsize=13.4, fontweight="bold", color="#FFFFFF", va="center", ha="left", transform=ax.transAxes, zorder=3
    )

    # --------------------------------------------------------------------------
    # B. READABLE RESEARCH-USE-ONLY WARNING BANNER
    # --------------------------------------------------------------------------
    draw_card(
        ax, 0.018, 0.848, 0.964, 0.070,
        facecolor="#FFF5F5", edgecolor="#F8B4B4", lw=1.1, radius=0.008, shadow=True
    )
    ax.add_patch(FancyBboxPatch(
        (0.018, 0.848), 0.006, 0.070, boxstyle="square,pad=0.0",
        facecolor="#DC2626", edgecolor="none", transform=ax.transAxes, zorder=3
    ))
    draw_warning_icon(ax, 0.042, 0.883, size=0.0115)

    ax.text(
        0.064, 0.903,
        "FOR RESEARCH USE ONLY — CANNOT SUBSTITUTE FOR PSYCHIATRIC CLINICAL DIAGNOSIS",
        fontsize=9.4, fontweight="bold", color="#991B1B",
        va="center", ha="left", transform=ax.transAxes, zorder=4
    )
    ax.text(
        0.064, 0.880,
        "This tool is restricted to exploratory risk-screening stratification (HAMD-17 ≥ 8 at 90 days) and must NOT be used as a standalone basis for initiating antidepressant therapy.",
        fontsize=8.2, color="#7F1D1D",
        va="center", ha="left", transform=ax.transAxes, zorder=4
    )
    ax.text(
        0.064, 0.861,
        "Outputs represent uncalibrated Random Forest probabilities (external calibration slope = 0.351); local recalibration is required prior to any routine clinical deployment.",
        fontsize=8.2, color="#7F1D1D",
        va="center", ha="left", transform=ax.transAxes, zorder=4
    )

    # --------------------------------------------------------------------------
    # C. VERTICAL DASHED DIVIDER
    # --------------------------------------------------------------------------
    ax.plot([0.348, 0.348], [0.025, 0.834], color="#CBD5E1", lw=1.1, ls="--", transform=ax.transAxes, zorder=2)

    # --------------------------------------------------------------------------
    # D. LEFT PANEL: 6 REFINED INPUT CARDS + OPTIMIZED RESET / CALCULATE BUTTONS
    # --------------------------------------------------------------------------
    lx = 0.018
    lw_card = 0.314
    ch = 0.111
    gap = 0.011
    top_y = 0.834

    draw_slider_card(
        ax, lx, top_y - ch, lw_card, ch,
        "1. Admission SII (×10⁹/L)  [Plt × Neut / Lymph]",
        synthetic_case["SII"], 50.0, 6000.0, val_fmt="{:.0f}",
        min_str="Min: 50", max_str="Max: 6000"
    )
    draw_radio_card(
        ax, lx, top_y - 2 * ch - gap, lw_card, ch,
        "2. Ruptured Aneurysm Location (3-Category Dummy)",
        ["Posterior circ. (Ref)", "Non-ACom anterior", "ACom artery"],
        selected_idx=int(synthetic_case["aneurysm_loc"])
    )
    draw_slider_card(
        ax, lx, top_y - 3 * ch - 2 * gap, lw_card, ch,
        "3. Admission Hunt–Hess Grade (I–V)",
        synthetic_case["Hunt_Hess_grade"], 1, 5, val_fmt="{:.0f}",
        min_str="Min: Grade I (1)", max_str="Max: Grade V (5)"
    )
    draw_slider_card(
        ax, lx, top_y - 4 * ch - 3 * gap, lw_card, ch,
        "4. Modified Fisher Scale (mFS, I–IV)",
        synthetic_case["modified_Fisher_scale"], 1, 4, val_fmt="{:.0f}",
        min_str="Min: Grade I (1)", max_str="Max: Grade IV (4)"
    )
    draw_slider_card(
        ax, lx, top_y - 5 * ch - 4 * gap, lw_card, ch,
        "5. Acute-Phase Admission TyG-Like Index",
        synthetic_case["TyG_index"], 6.50, 11.50, val_fmt="{:.2f}",
        min_str="Min: 6.50", max_str="Max: 11.50"
    )
    draw_slider_card(
        ax, lx, top_y - 6 * ch - 5 * gap, lw_card, ch,
        "6. Admission NAR (×10⁹/g)  [Neut / Albumin]",
        synthetic_case["NAR"], 0.02, 0.80, val_fmt="{:.2f}",
        min_str="Min: 0.02", max_str="Max: 0.80"
    )

    btn_y = 0.026
    btn_h = 0.058
    draw_card(ax, lx + 0.008, btn_y, 0.138, btn_h, facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.1, radius=0.011, shadow=True)
    ax.text(
        lx + 0.008 + 0.069, btn_y + btn_h / 2, "Reset",
        fontsize=10.2, fontweight="bold", color="#334155",
        va="center", ha="center", transform=ax.transAxes, zorder=3
    )

    draw_card(ax, lx + 0.164, btn_y, 0.142, btn_h, facecolor="#1D6FA5", edgecolor="#155783", lw=1.1, radius=0.011, shadow=True)
    ax.text(
        lx + 0.164 + 0.071, btn_y + btn_h / 2, "Calculate",
        fontsize=10.2, fontweight="bold", color="#FFFFFF",
        va="center", ha="center", transform=ax.transAxes, zorder=3
    )

    # --------------------------------------------------------------------------
    # E. RIGHT PANEL — TOP CARD: REORGANIZED NOTES WITH BOLD HIGHLIGHTS
    # --------------------------------------------------------------------------
    rx = 0.366
    rw = 0.616
    draw_card(ax, rx, 0.642, rw, 0.192, shadow=True)
    ax.text(
        rx + 0.016, 0.818, "Model, Scope of Applicability & Threshold Rationale",
        fontsize=10.6, fontweight="bold", color="#0F3460",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    bullet_blocks = [
        (0.785, [
            ("• Target Population: ", True, "#0F3460"),
            ("Adult (", False, None), ("≥18 y", True, "#0F172A"),
            (") aSAH survivors admitted ", False, None), ("≤48 h", True, "#0F172A"),
            (" post-ictus achieving successful clipping/coiling (baseline ", False, None),
            ("mRS < 3", True, "#0F172A"), (",", False, None),
        ]),
        (0.761, [
            ("   no premorbid psychiatric history, retaining capacity for ", False, None),
            ("90-day HAMD-17", True, "#0F172A"),
            (" assessment). Do NOT extrapolate to unselected or severe-aphasia cases.", False, None),
        ]),
        (0.730, [
            ("• Predictors & Units: ", True, "#0F3460"),
            ("Admission (", False, None), ("≤24 h", True, "#0F172A"),
            (") SII (×10⁹/L), NAR (×10⁹/g), non-fasting TyG-like index = ln[(TG×88.57×Glu×18.018)/2], Hunt–Hess (I–V),", False, None),
        ]),
        (0.706, [
            ("   mFS (I–IV), and 3-category dummy-encoded aneurysm location (Posterior = Ref). TreeSHAP values are conditional (non-causal).", False, None),
        ]),
        (0.675, [
            ("• Locked Thresholds: ", True, "#0F3460"),
            ("Primary Center 1 OOF-locked Youden cutoff = ", False, None), ("0.328", True, "#B91C1C"),
            (" (External Center 2: Sens ", False, None), ("70.3%", True, "#0F172A"),
            (", Spec ", False, None), ("89.1%", True, "#0F172A"),
            (", NPV ", False, None), ("91.2%", True, "#0F172A"),
            ("); ", False, None), ("0.500", True, "#0F172A"), (" = reference.", False, None),
        ]),
    ]
    for y_pos, segs in bullet_blocks:
        draw_rich_line(ax, fig, rx + 0.016, y_pos, segs, fontsize=7.85, default_color="#334155")

    # --------------------------------------------------------------------------
    # F. RIGHT PANEL — MIDDLE CARD: ENHANCED EXACT RF TREESHAP PLOT
    #    (Increased vertical spacing between X-axis label and Note text)
    # --------------------------------------------------------------------------
    draw_card(ax, rx, 0.212, rw, 0.416, shadow=True)

    # Shifted upward (bottom=0.306, height=0.270) so X-label and Note have generous whitespace
    ax_shap = fig.add_axes([0.568, 0.306, 0.392, 0.270], facecolor="#FFFFFF")

    order = np.argsort(np.abs(shap_vals))
    labels_ord = [DISPLAY_LABELS[i] for i in order]
    vals_ord = shap_vals[order]
    colors = ["#D9534F" if v >= 0 else "#2B7BBA" for v in vals_ord]

    bars = ax_shap.barh(
        labels_ord, vals_ord, color=colors, height=0.58,
        edgecolor="#1E293B", linewidth=0.5, alpha=0.92, zorder=3
    )
    ax_shap.axvline(0.0, color="#334155", linewidth=1.1, linestyle="--", zorder=4)

    max_abs = max(0.05, float(np.max(np.abs(vals_ord))))
    ax_shap.set_xlim(-max_abs * 1.38, max_abs * 1.38)

    for bar, val in zip(bars, vals_ord):
        offset = max_abs * 0.045 if val >= 0 else -max_abs * 0.045
        ha = "left" if val >= 0 else "right"
        ax_shap.text(
            val + offset, bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", ha=ha,
            fontsize=9.4, fontweight="bold", color="#0F172A"
        )

    ax_shap.set_xlabel(
        "Exact RF TreeSHAP Contribution (Predicted Probability Scale)",
        fontsize=9.6, fontweight="bold", color="#1E293B", labelpad=6
    )
    ax_shap.set_title(
        f"Individualized Feature Attribution (Exact RF TreeSHAP)  |  Base Prob = {base_prob:.3f} → Predicted Prob = {pred_prob:.3f}",
        fontsize=10.3, fontweight="bold", color="#0F3460", pad=11, loc="center"
    )
    ax_shap.tick_params(axis="y", labelsize=9.3, colors="#0F172A")
    ax_shap.tick_params(axis="x", labelsize=8.8, colors="#475569")
    ax_shap.spines[["top", "right"]].set_visible(False)
    ax_shap.spines[["left", "bottom"]].set_color("#94A3B8")
    ax_shap.grid(axis="x", linestyle=":", alpha=0.65, color="#CBD5E1", zorder=0)

    # Note placed cleanly at the bottom of the card with ample clearance below the X-axis label
    ax.text(
        rx + 0.016, 0.220,
        "Note: Red bars (+) increase predicted probability of 90-day CDS; blue bars (−) decrease predicted probability (model_output='raw', tree_path_dependent).",
        fontsize=7.6, style="italic", color="#64748B", va="bottom", ha="left", transform=ax.transAxes, zorder=3
    )

    # --------------------------------------------------------------------------
    # G. RIGHT PANEL — BOTTOM CARD: PROMINENT PREDICTION OUTPUT
    # --------------------------------------------------------------------------
    draw_card(ax, rx, 0.026, rw, 0.172, shadow=True)
    ax.text(
        rx + 0.016, 0.183, "Prediction Output (Uncalibrated Random Forest Probability)",
        fontsize=10.4, fontweight="bold", color="#0F3460",
        va="top", ha="left", transform=ax.transAxes, zorder=3
    )

    is_high = pred_prob >= LOCKED_YOUDEN_CUTOFF
    prob_color = "#DC2626" if is_high else "#059669"
    badge_bg = "#DC2626" if is_high else "#059669"
    badge_txt = "Higher Screening Risk (≥ 0.328)" if is_high else "Lower Screening Risk (< 0.328)"

    ax.text(
        rx + 0.016, 0.125,
        "Uncalibrated Predicted Probability of\n90-Day CDS (HAMD-17 ≥ 8):",
        fontsize=9.4, fontweight="bold", color="#1E293B", linespacing=1.28,
        va="center", ha="left", transform=ax.transAxes, zorder=3
    )
    ax.text(
        rx + 0.325, 0.125,
        f"{pred_prob * 100:.1f}%",
        fontsize=26.0, fontweight="bold", color=prob_color,
        va="center", ha="center", transform=ax.transAxes, zorder=3
    )
    ax.text(
        rx + 0.495, 0.125,
        f"   {badge_txt}   ",
        fontsize=9.8, fontweight="bold", color="#FFFFFF",
        va="center", ha="center", transform=ax.transAxes, zorder=4,
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.28", facecolor=badge_bg, edgecolor="none")
    )

    ax.plot([rx + 0.016, rx + rw - 0.016], [0.082, 0.082], color="#E2E8F0", lw=1.0, transform=ax.transAxes, zorder=3)
    ax.text(
        rx + 0.016, 0.062,
        f"Illustrative Case Status: Hypothetical / Synthetic Example (No Real Patient Identifiers Displayed)  |  Locked Cutoff = {LOCKED_YOUDEN_CUTOFF:.3f} (Benchmark = {BENCHMARK_CUTOFF:.3f})",
        fontsize=7.6, fontweight="bold", color="#475569", va="center", ha="left", transform=ax.transAxes, zorder=3
    )
    ax.text(
        rx + 0.016, 0.041,
        "Disclaimer: Exploratory research risk-screening output only — uncalibrated RF probability; does NOT constitute a DSM-5 psychiatric diagnosis or treatment indication.",
        fontsize=7.4, color="#64748B", va="center", ha="left", transform=ax.transAxes, zorder=3
    )

    # Save 1000 DPI JPG (with high-quality Pillow parameters) + Vector PDF
    try:
        fig.savefig(
            OUT_JPG,
            dpi=1000,
            format="jpg",
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            pil_kwargs={"quality": 95, "subsampling": 0},
        )
    except TypeError:
        fig.savefig(
            OUT_JPG,
            dpi=1000,
            format="jpg",
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )

    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[SUCCESS] 已生成 1000 DPI JPG 及矢量 PDF:\n  JPG (1000 DPI): {OUT_JPG}\n  PDF: {OUT_PDF}")
    print(f"[INFO] 选中的虚拟高风险示例: {synthetic_case}")
    print(f"[INFO] 虚拟示例预测概率 = {pred_prob:.4f} (Base Prob = {base_prob:.4f}, 校验和 = {base_prob + np.sum(shap_vals):.4f})")


if __name__ == "__main__":
    render_figure()