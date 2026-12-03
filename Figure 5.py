"""
Figure 4 (Final CAS Q1 / The Lancet / TRIPOD+AI Publication Standard):
Exact Random Forest TreeSHAP Feature Attribution on the Predicted Probability Scale

Key Revisions Addressing Reviewer Comment 16 (Harmonized with Comments 7, 8 & 9):
1. Removed the redundant inset doughnut chart from Panel A.
2. Fitted the finalized locked 6-variable Random Forest model on Center 1 (N = 426, random_state = 42).
3. Applied exact SI-to-mass conversion for the acute-phase admission TyG-like index and
   dummy-encoded 3-category ruptured aneurysm location (Ref = posterior circulation).
4. Computed exact Random Forest TreeSHAP on the predicted probability scale
   (model_output="raw", feature_perturbation="tree_path_dependent").
"""

# ---------------------------- 0. 环境兼容补丁 ----------------------------
import importlib.abc
import importlib.util
import re
import sys
import types
import packaging.version as _pv

# 补丁 1：必须在 import matplotlib 之前执行，兼容 packaging 无法解析 '2.9.0.post0'
_orig_parse = _pv.parse


def _safe_parse(version):
    try:
        return _orig_parse(version)
    except _pv.InvalidVersion:
        cleaned = re.sub(r"\.post\d+", "", str(version).strip())
        return _orig_parse(cleaned)


_pv.parse = _safe_parse

# 补丁 2：必须在 import shap 之前执行，完整模拟 numba 包及子模块（如 numba.typed），
# 绕过 numba 与 NumPy 2.5 的版本限制（TreeExplainer 底层使用 C++ 扩展，不影响计算精度）
for _mod_name in [k for k in sys.modules if k == "numba" or k.startswith("numba.")]:
    del sys.modules[_mod_name]


def _noop_decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]

    def _wrapper(fn):
        return fn

    return _wrapper


class _DummyTypedList(list):
    @classmethod
    def empty_list(cls, *args, **kwargs):
        return cls()


class _DummyTypedDict(dict):
    @classmethod
    def empty(cls, *args, **kwargs):
        return cls()


class _DummyNumbaAttr:
    def __init__(self, name="numba_attr"):
        self._name = name

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return self

    def __getitem__(self, item):
        return self

    def __getattr__(self, item):
        return _DummyNumbaAttr(f"{self._name}.{item}")

    def __bool__(self):
        return False


class _DummyNumbaModule(types.ModuleType):
    def __init__(self, fullname):
        super().__init__(fullname)
        self.__path__ = []
        self.__package__ = fullname
        self.__version__ = "0.60.0"
        self.njit = _noop_decorator
        self.jit = _noop_decorator
        self.vectorize = _noop_decorator
        self.guvectorize = _noop_decorator
        self.generated_jit = _noop_decorator
        self.cfunc = _noop_decorator
        self.stencil = _noop_decorator
        self.prange = range
        self.List = _DummyTypedList
        self.Dict = _DummyTypedDict

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name.endswith("Warning"):
            cls = type(name, (Warning,), {})
            setattr(self, name, cls)
            return cls
        if name.endswith("Error"):
            cls = type(name, (Exception,), {})
            setattr(self, name, cls)
            return cls
        attr = _DummyNumbaAttr(f"{self.__name__}.{name}")
        setattr(self, name, attr)
        return attr


class _DummyNumbaFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "numba" or fullname.startswith("numba."):
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _DummyNumbaModule(spec.name)

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _DummyNumbaFinder())

# 补丁 3：解除 Pillow 针对 1000 DPI 超大像素图像（约 1.23 亿像素）的默认上限限制
try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
except ImportError:
    pass

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from sklearn.ensemble import RandomForestClassifier
import shap

warnings.filterwarnings("ignore")

# ---------------------------- 1. 路径与基础配置 ----------------------------
ROOT = Path(r"C:\Users\HW\Desktop\11.18_Boge\Xuyaoxiugai\Figure 4\新")
DATA_FILE = ROOT / "训练中心队列.csv"

OUTPUT_DIR = ROOT / "outputs" / "figures"
OUTPUT_PNG = OUTPUT_DIR / "Figure_4_Lancet_SHAP_Final.png"
OUTPUT_JPG = OUTPUT_DIR / "Figure_4_Lancet_SHAP_Final.jpg"
OUTPUT_PDF = OUTPUT_DIR / "Figure_4_Lancet_SHAP_Final.pdf"
OUTPUT_TIF = OUTPUT_DIR / "Figure_4_Lancet_SHAP_Final.tif"

EXPORT_DPI = 1000
SEED = 42
LOCKED_RF_PARAMS = dict(
    n_estimators=500,
    max_depth=7,
    min_samples_leaf=4,
    max_features=0.70,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=-1,
)

FEATURE_KEYS = [
    "SII",
    "NAR",
    "TyG_like",
    "Hunt_Hess_grade",
    "modified_Fisher_scale",
    "aneurysm_location_3cat",
]

LABELS = {
    "SII": "Admission SII (×10⁹/L)",
    "NAR": "Admission NAR (×10⁹/g)",
    "TyG_like": "Acute-phase admission\nTyG-like index",
    "Hunt_Hess_grade": "Admission Hunt–Hess grade\n(Grades I–V)",
    "modified_Fisher_scale": "Modified Fisher scale\n(mFS; Grades I–IV)",
    "aneurysm_location_3cat": "Ruptured aneurysm location\n(3-category dummy)",
}


def symmetric_beeswarm_offsets(x: np.ndarray, bin_width: float, step: float) -> np.ndarray:
    """Deterministic local stacking that visually matches a SHAP beeswarm."""
    bins = np.floor((x - x.min()) / max(bin_width, 1e-9)).astype(int)
    offsets = np.zeros(len(x), dtype=float)
    for b in np.unique(bins):
        ids = np.flatnonzero(bins == b)
        levels = np.zeros(len(ids), dtype=float)
        for k in range(1, len(ids)):
            level = (k + 1) // 2
            levels[k] = level if k % 2 else -level
        offsets[ids] = levels * step
    return offsets


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found at: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    # 精确 SI 单位换算急性期入院类 TyG 指标（mmol/L -> mg/dL）
    if {"TG_mmol_L", "glucose_mmol_L"}.issubset(df.columns):
        tyg_vals = np.log(
            (pd.to_numeric(df["TG_mmol_L"], errors="coerce") * 88.57
             * pd.to_numeric(df["glucose_mmol_L"], errors="coerce") * 18.018) / 2.0
        )
    else:
        tyg_col = "TyG index" if "TyG index" in df.columns else "TyG_index"
        tyg_vals = pd.to_numeric(df[tyg_col], errors="coerce")

    # 构建最终锁定的 6 预测变量（7 列哑变量矩阵）
    X_model = pd.DataFrame({
        "SII": pd.to_numeric(df["SII"], errors="coerce"),
        "NAR": pd.to_numeric(df["NAR"], errors="coerce"),
        "TyG_like": tyg_vals,
        "Hunt_Hess_grade": pd.to_numeric(df["Hunt_Hess_grade"], errors="coerce"),
        "modified_Fisher_scale": pd.to_numeric(df["modified_Fisher_scale"], errors="coerce"),
        "loc_nonACom": (pd.to_numeric(df["aneurysm_location_risk"], errors="coerce") == 1).astype(float),
        "loc_ACom": (pd.to_numeric(df["aneurysm_location_risk"], errors="coerce") == 2).astype(float),
    })
    X_model = X_model.fillna(X_model.median(numeric_only=True))
    y = df["depression_90d"].astype(int).values

    # 拟合最终锁定的 6 变量随机森林模型（Center 1 全量开发队列 N = 426）
    rf_model = RandomForestClassifier(**LOCKED_RF_PARAMS)
    rf_model.fit(X_model, y)

    # 精确 Random Forest TreeSHAP（预测概率尺度: model_output="raw", tree_path_dependent）
    explainer = shap.TreeExplainer(
        rf_model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )
    sv_raw = explainer.shap_values(X_model)
    if isinstance(sv_raw, list):
        shap_7col = np.asarray(sv_raw[1], dtype=float)
    elif np.ndim(sv_raw) == 3:
        shap_7col = np.asarray(sv_raw[:, :, 1], dtype=float)
    else:
        shap_7col = np.asarray(sv_raw, dtype=float)

    # 按 Shapley 可加性将动脉瘤位置 2 个互斥哑变量合并为单一 3 分类位置贡献值
    shap_6feat = np.column_stack([
        shap_7col[:, 0],
        shap_7col[:, 1],
        shap_7col[:, 2],
        shap_7col[:, 3],
        shap_7col[:, 4],
        shap_7col[:, 5] + shap_7col[:, 6],
    ])

    X_color = np.column_stack([
        X_model["SII"].to_numpy(),
        X_model["NAR"].to_numpy(),
        X_model["TyG_like"].to_numpy(),
        X_model["Hunt_Hess_grade"].to_numpy(),
        X_model["modified_Fisher_scale"].to_numpy(),
        pd.to_numeric(df["aneurysm_location_risk"], errors="coerce").fillna(0).to_numpy(),
    ])

    importance = np.abs(shap_6feat).mean(axis=0)
    order = np.argsort(importance)[::-1]
    ordered_keys = [FEATURE_KEYS[i] for i in order]
    ordered_labels = [LABELS[k] for k in ordered_keys]
    ordered_importance = importance[order]
    ordered_shap = shap_6feat[:, order]
    ordered_X = X_color[:, order]
    shares = ordered_importance / ordered_importance.sum() * 100.0

    # ------------------ 2. 中科院 1 区 / Lancet 视觉规范设置 ------------------
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "figure.dpi": 300,
            "savefig.dpi": EXPORT_DPI,
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "text.color": "#1A1A1A",
            "axes.labelcolor": "#1A1A1A",
            "xtick.color": "#1A1A1A",
            "ytick.color": "#1A1A1A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    bar_colors = ["#1B365D", "#2B7BBA", "#38A3A5", "#8B5FBF", "#E09F3E", "#C0392B"]
    feature_cmap = LinearSegmentedColormap.from_list(
        "lancet_diverging", ["#1D3557", "#457B9D", "#EBEBD3", "#E63946", "#8D0801"]
    )

    fig = plt.figure(figsize=(16.2, 7.6), dpi=300)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.00, 1.15], wspace=0.48)
    ax_bar = fig.add_subplot(grid[0, 0])
    ax_swarm = fig.add_subplot(grid[0, 1])
    ypos = np.arange(len(ordered_labels))

    # ==================== Panel A: 纯净水平条形图（已删除重复环形图） ====================
    ax_bar.barh(ypos, ordered_importance, color=bar_colors, height=0.56, edgecolor="none", alpha=0.92)
    ax_bar.set_yticks(ypos)
    ax_bar.set_yticklabels(ordered_labels, fontsize=10.4, fontweight="bold", linespacing=1.12)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Mean |SHAP value| (predicted probability scale)", fontsize=11, fontweight="bold", labelpad=8)
    ax_bar.set_title("Global Feature Attribution (Mean |SHAP|)", fontsize=12.0, fontweight="bold", pad=12, loc="left")
    ax_bar.grid(axis="x", linestyle=":", linewidth=0.75, color="#D5D5D5", zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.tick_params(axis="y", length=0, pad=10)
    ax_bar.tick_params(axis="x", length=4.0, width=1.0, direction="out")

    xmax = ordered_importance.max() * 1.34
    ax_bar.set_xlim(0, xmax)

    for i, (val, share) in enumerate(zip(ordered_importance, shares)):
        ax_bar.text(
            val + xmax * 0.02,
            i,
            f"{val:.3f} ({share:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.8,
            color="#1A1A1A",
            fontweight="semibold",
        )

    ax_bar.text(-0.34, 1.07, "A", transform=ax_bar.transAxes, fontsize=16, fontweight="bold", va="top", ha="left")

    # ==================== Panel B: 精确概率尺度 SHAP 蜂群图 ====================
    global_span = np.ptp(ordered_shap)
    rng = np.random.default_rng(SEED)

    for row in range(len(ordered_labels)):
        s = ordered_shap[:, row]
        v = ordered_X[:, row]
        normalized = (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v) + 1e-12)
        offsets = symmetric_beeswarm_offsets(s, global_span / 65.0, 0.026)
        offsets += rng.normal(0, 0.0025, len(s))

        ax_swarm.scatter(
            s,
            row + offsets,
            c=normalized,
            cmap=feature_cmap,
            norm=Normalize(0, 1),
            s=24,
            alpha=0.82,
            linewidths=0.15,
            edgecolors="none",
            rasterized=False,
        )

    ax_swarm.axvline(0.0, color="#475569", linestyle="--", lw=1.0, zorder=0)
    ax_swarm.set_yticks(ypos)
    ax_swarm.set_yticklabels(ordered_labels, fontsize=10.4, fontweight="bold", linespacing=1.12)
    ax_swarm.invert_yaxis()
    ax_swarm.set_xlabel("SHAP value (impact on predicted probability of 90-day CDS)", fontsize=11, fontweight="bold", labelpad=8)
    ax_swarm.set_title("Individual-Level SHAP Distribution (N = 426)", fontsize=12.0, fontweight="bold", pad=12, loc="left")
    ax_swarm.grid(axis="y", linestyle=":", linewidth=0.75, color="#D5D5D5", zorder=0)
    ax_swarm.tick_params(axis="y", length=0, pad=10)
    ax_swarm.tick_params(axis="x", length=4.0, width=1.0, direction="out")
    ax_swarm.spines[["top", "right"]].set_visible(False)

    xpad = global_span * 0.08
    ax_swarm.set_xlim(ordered_shap.min() - xpad, ordered_shap.max() + xpad)
    ax_swarm.text(-0.34, 1.07, "B", transform=ax_swarm.transAxes, fontsize=16, fontweight="bold", va="top", ha="left")

    # ==================== 颜色条 (Colorbar) ====================
    cbar_ax = fig.add_axes([0.93, 0.20, 0.011, 0.60])
    cbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=feature_cmap),
        cax=cbar_ax,
        orientation="vertical",
    )
    cbar.set_ticks([])
    cbar.outline.set_visible(False)
    cbar.ax.text(1.5, 1.00, "High", va="center", ha="left", fontsize=10, fontweight="bold", color="#8D0801")
    cbar.ax.text(1.5, 0.00, "Low", va="center", ha="left", fontsize=10, fontweight="bold", color="#1D3557")
    cbar.set_label("Feature value", rotation=90, labelpad=36, fontsize=11, fontweight="bold")

    fig.subplots_adjust(left=0.17, right=0.905, bottom=0.13, top=0.89)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig.savefig(OUTPUT_PNG, dpi=EXPORT_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_JPG, dpi=EXPORT_DPI, bbox_inches="tight", facecolor="white", pil_kwargs={"quality": 100, "subsampling": 0})
    fig.savefig(OUTPUT_PDF, dpi=EXPORT_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_TIF, dpi=EXPORT_DPI, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    print(f"[OK] Revised Figure 4 ({EXPORT_DPI} DPI) saved successfully to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()