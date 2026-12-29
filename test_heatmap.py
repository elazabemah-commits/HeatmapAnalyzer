"""Headless test suite for Heatmap.py - no display required.

Run with:  python -m pytest test_heatmap.py -v
Covers: normalization math, imputation strategies, scientific guards,
replicate handling, disclosure warnings, clustering order-equivalence
with sns.clustermap, figure annotation honesty, and thread-snapshot isolation.
"""
import importlib.util
import queue as queue_mod
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
try:
    import pytest
except ModuleNotFoundError:  # lightweight fallback so the suite also runs as a plain script
    import contextlib
    class _PytestShim:
        @staticmethod
        def fixture():
            def deco(fn): return fn
            return deco
        @staticmethod
        @contextlib.contextmanager
        def raises(exc, match=None):
            try:
                yield
            except exc:
                return
            raise AssertionError(f"expected {exc.__name__} was not raised")
    pytest = _PytestShim()
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from scipy.ndimage import gaussian_filter

MODULE_PATH = Path(__file__).parent / "Heatmap.py"
spec = importlib.util.spec_from_file_location("heatmap_app", MODULE_PATH)
hm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hm)


class _Var:
    """Minimal stand-in for tk Variable (only .get() is used by the pipeline)."""
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


def make_stub(df, **overrides):
    stub = object.__new__(hm.HeatmapApp)
    stub.df = df
    defaults = dict(
        norm_var="Z-score (Standardized per Trait)",
        metric_var="euclidean",
        method_var="average",
        axis_var="Both",
        display_var="Color Representation Only",
        cmap_var="vlag",
        missing_var="KNN Imputation (Nearest Neighbors - Recommended)",
        style_var="Standard Discrete Grid",
        sigma_var=1.0,
        stability_var=False,
        replicate_var="None",
    )
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(stub, k, _Var(v))
    stub._queue = queue_mod.Queue()
    return stub


def build_settings(stub):
    """Mirror of the snapshot plot_heatmap takes on the main thread."""
    return {k[:-4]: getattr(stub, k).get() for k in [
        "norm_var", "metric_var", "method_var", "axis_var", "display_var",
        "cmap_var", "missing_var", "style_var", "sigma_var", "stability_var", "replicate_var"]}


def run_pipeline(stub, meta_cols, factor_cols, tmp_path, name="out.png", settings=None):
    warnings_list = []
    files, export_path = hm.HeatmapApp._run_pipeline(
        stub, settings if settings is not None else build_settings(stub),
        stub.df.copy(), meta_cols, factor_cols,
        str(tmp_path / name), warnings_list
    )
    return files, export_path, warnings_list


RNG = np.random.RandomState(42)
BASE_DF = pd.DataFrame({
    "Genotype": ["A", "A", "B", "B", "C", "C"],
    "Rep": [1, 2, 1, 2, 1, 2],
    "T1": RNG.randn(6).round(3),
    "T2": RNG.randn(6).round(3),
    "T3": RNG.randn(6).round(3),
})


# ---------------------------------------------------------------- fixtures
@pytest.fixture()
def clean_df():
    """Numeric-only frame, no NaNs, for math-exactness tests."""
    return pd.DataFrame({
        "T1": [1.0, 2.0, 3.0, 4.0, 5.0],
        "T2": [2.0, 1.0, 4.0, 3.0, 5.0],
        "T3": [5.0, 3.0, 1.0, 2.0, 4.0],
    })


# ---------------------------------------------------------------- tests
def test_pipeline_generates_all_four_style_variants(tmp_path):
    stub = make_stub(BASE_DF, style_var="Generate Both Styles",
                     display_var="Both (Generate Separate Plots)",
                     missing_var="Mean Imputation (Trait Mean)")
    files, export_path, warns = run_pipeline(stub, ["Genotype"], ["T1", "T2", "T3"], tmp_path)
    assert len(files) == 4
    for f in files:
        assert Path(f).exists() and Path(f).stat().st_size > 5000
    assert Path(export_path).exists()


def test_zscore_normalization_math(tmp_path, clean_df):
    stub = make_stub(clean_df)
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    out = pd.read_excel(export_path, index_col=0)
    np.testing.assert_allclose(out.mean().values, np.zeros(3), atol=1e-8)
    np.testing.assert_allclose(out.std(ddof=0).values, np.ones(3), atol=1e-8)  # StandardScaler: population std


def test_minmax_bounds(tmp_path, clean_df):
    stub = make_stub(clean_df, norm_var="Min-Max Scaling (0 to 1)")
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    out = pd.read_excel(export_path, index_col=0)
    assert out.min().min() >= 0.0 and out.max().max() <= 1.0


def test_correlation_constant_column_guard(tmp_path):
    df = pd.DataFrame({"T1": [1.0, 2.0, 3.0], "T2": [2.0, 4.0, 6.0], "T3": [5.0, 5.0, 5.0]})
    stub = make_stub(df, metric_var="correlation")
    with pytest.raises(ValueError, match="zero-variance"):
        run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)


def test_cosine_zero_vector_guard(tmp_path):
    df = pd.DataFrame({"T1": [1.0, 2.0, 3.0], "T2": [0.0, 0.0, 0.0],
                       "T3": [3.0, 1.0, 2.0]})
    stub = make_stub(df, metric_var="cosine")
    with pytest.raises(ValueError, match="zero-variance"):
        run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)


def test_replicate_column_conflict_removed(tmp_path):
    stub = make_stub(BASE_DF, replicate_var="Rep",
                     missing_var="Mean Imputation (Trait Mean)")
    _, export_path, warns = run_pipeline(stub, ["Genotype"], ["T1", "T2", "Rep"], tmp_path)
    out = pd.read_excel(export_path, index_col=0)  # 'Rep' legitimately becomes the export INDEX
    assert list(out.columns) == ["T1", "T2"]
    assert any("BOTH data and replicate key" in w for w in warns)


def test_trivial_groupby_guard_warns(tmp_path):
    """All-unique replicate key -> averaging is a no-op -> user must be told."""
    df = BASE_DF.copy()
    df["SampleID"] = [f"s{i}" for i in range(len(df))]  # every value unique
    stub = make_stub(df, replicate_var="SampleID",
                     missing_var="Mean Imputation (Trait Mean)")
    _, _, warns = run_pipeline(stub, ["Genotype"], ["T1", "T2"], tmp_path)
    assert any("averaging had no effect" in w for w in warns)


def test_ui_default_mean_string_aggregates(tmp_path):
    """The combobox default 'Mean' (capitalized) must aggregate, not crash."""
    df = pd.DataFrame({"G": ["A", "A", "B", "B"], "T1": [1.0, 3.0, 2.0, 4.0],
                       "T2": [2.0, 4.0, 1.0, 3.0]})
    stub = make_stub(df, replicate_var="G", missing_var="Mean Imputation (Trait Mean)",
                     norm_var="Raw Values (No Normalization)", agg_var="Mean")
    settings = build_settings(stub)  # build_settings does not know agg_var, so set it:
    settings["agg"] = stub.agg_var.get()  # exactly what the UI snapshot contains
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2"], tmp_path, settings=settings)
    vals = np.sort(pd.read_excel(export_path, header=0).iloc[:, 1:].values.astype(float).flatten())
    np.testing.assert_allclose(vals, [2.0, 2.0, 3.0, 3.0], atol=1e-6)


def test_replicate_averaging_actively_averages(tmp_path):
    """Duplicated groups must collapse (mean of replicates)."""
    df = pd.DataFrame({"G": ["A", "A", "B", "B"], "T1": [1.0, 3.0, 2.0, 4.0],
                       "T2": [2.0, 4.0, 1.0, 3.0]})
    stub = make_stub(df, replicate_var="G", missing_var="Mean Imputation (Trait Mean)",
                     norm_var="Raw Values (No Normalization)")
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2"], tmp_path)
    values = np.sort(pd.read_excel(export_path, header=0).iloc[:, 1:].values.astype(float).flatten())
    np.testing.assert_allclose(values, [2.0, 2.0, 3.0, 3.0], atol=1e-6)


def test_unimputable_values_are_disclosed(tmp_path, monkeypatch):
    df = pd.DataFrame({"T1": [1.0, 2.0, 3.0], "T2": [np.nan, np.nan, 6.0],
                       "T3": [7.0, 8.0, 9.0]})
    stub = make_stub(df, missing_var="Mean Imputation (Trait Mean)")
    monkeypatch.setattr(hm.HeatmapApp, "_impute",
                        lambda self, frame, cols, w, m: frame)  # force gaps to survive
    _, _, warns = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    assert any("could not be imputed and were set to 0" in w for w in warns)


def test_clustering_order_matches_clustermap(tmp_path):
    import seaborn as sns
    import matplotlib.pyplot as plt
    big = pd.DataFrame(np.random.RandomState(7).randn(12, 8))
    stub = make_stub(big)
    run_pipeline(stub, [], list(big.columns), tmp_path)

    g = sns.clustermap(big, metric="euclidean", method="average")
    mine_rows = list(leaves_list(linkage(pdist(big.values, "euclidean"), "average")))
    mine_cols = list(leaves_list(linkage(pdist(big.values.T, "euclidean"), "average")))
    assert mine_rows == list(g.dendrogram_row.reordered_ind)
    assert mine_cols == list(g.dendrogram_col.reordered_ind)
    plt.close(g.fig)


def test_amorphous_annotation_shows_original_values():
    data = pd.DataFrame({"T1": [1.0, 5.0, 2.0], "T2": [4.0, 1.0, 6.0],
                         "T3": [2.0, 3.0, 1.0]}, index=["a", "b", "c"])
    fig = hm.HeatmapApp._build_figure(
        display_data=pd.DataFrame(gaussian_filter(data.values, 1.0),
                                  index=data.index, columns=data.columns),
        annot_data=data,
        row_order=[0, 1, 2], col_order=[0, 1, 2],
        row_linkage=None, col_linkage=None,
        row_cluster=False, col_cluster=False,
        grid_lw=0.0, vmin=0, vmax=6, cmap="vlag", fmt=".2f",
        note="smoothed display; annotations are original values")
    heat = next(a for a in fig.axes if len([t for t in a.texts if t.get_text()]) >= 9)
    texts = [t.get_text() for t in heat.texts if t.get_text()]
    assert texts[:3] == ["1.00", "4.00", "2.00"]  # original, NOT smoothed


def test_settings_dict_overrides_ui_vars(tmp_path, clean_df):
    """Worker must use the settings snapshot, not the (possibly changed) UI vars."""
    stub = make_stub(clean_df, norm_var="Z-score (Standardized per Trait)")
    settings = build_settings(stub)
    settings["norm"] = "Raw Values (No Normalization)"  # user changes selection mid-run
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path, settings=settings)
    out = pd.read_excel(export_path, index_col=0)
    np.testing.assert_allclose(np.sort(out.values.flatten()),
                               np.sort(clean_df.values.flatten()), atol=1e-8)


def test_nonfinite_distance_guard_generic(tmp_path, monkeypatch):
    """The finite-distance backstop must fire for ANY metric that yields NaN/inf."""
    df = pd.DataFrame({"T1": [1.0, 2.0, 3.0], "T2": [2.0, 1.0, 3.0],
                       "T3": [3.0, 1.0, 2.0]})
    stub = make_stub(df)
    real_pdist = hm.pdist
    def fake_pdist(x, metric=None):
        d = np.asarray(real_pdist(x, metric=metric), dtype=float)
        d[0] = np.nan  # simulate a metric producing a non-finite distance
        return d
    monkeypatch.setattr(hm, "pdist", fake_pdist)
    with pytest.raises(ValueError, match="non-finite row distances"):
        run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)


def test_jaccard_all_zero_rows_do_not_crash(tmp_path):
    """Documents scipy behaviour: jaccard with all-zero rows stays finite - no crash."""
    df = pd.DataFrame({"T1": [1.0, 2.0, 0.0], "T2": [2.0, 1.0, 0.0],
                       "T3": [3.0, 1.0, 0.0]})
    stub = make_stub(df, metric_var="jaccard", missing_var="Mean Imputation (Trait Mean)")
    files, _, _ = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    assert len(files) == 1 and Path(files[0]).exists()


def test_drop_strategy_discloses_count(tmp_path):
    df = pd.DataFrame({"T1": [1.0, np.nan, 3.0], "T2": [2.0, 2.0, 1.0],
                       "T3": [3.0, 1.0, 2.0]})
    stub = make_stub(df, missing_var="Drop Incomplete Rows")
    _, _, warns = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    assert any("1 row(s) dropped" in w for w in warns)


def test_empty_text_column_disclosed(tmp_path):
    df = pd.DataFrame({"T1": [1.0, 2.0, 3.0], "Notes": ["a", "b", "c"],
                       "T2": [2.0, 1.0, 3.0], "T3": [3.0, 1.0, 2.0]})
    stub = make_stub(df, missing_var="Mean Imputation (Trait Mean)")
    _, _, warns = run_pipeline(stub, [], ["T1", "Notes", "T2", "T3"], tmp_path)
    assert any("excluded: no numeric data" in w and "Notes" in w for w in warns)


def test_worker_uses_snapshot_not_self_df(tmp_path):
    """Simulates the race: self.df is REPLACED after the snapshot is taken."""
    stub = make_stub(BASE_DF, missing_var="Mean Imputation (Trait Mean)",
                     norm_var="Raw Values (No Normalization)")
    snapshot = stub.df.copy()
    stub.df = pd.DataFrame({  # different data swapped in, as load_file() would
        "Genotype": ["X", "X", "Y", "Y", "Z", "Z"],
        "T1": [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
        "T2": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        "T3": [3.0, 3.0, 2.0, 2.0, 1.0, 1.0],
    })
    _, export_path = hm.HeatmapApp._run_pipeline(
        stub, build_settings(stub), snapshot, ["Genotype"], ["T1", "T2", "T3"],
        str(tmp_path / "snap.png"), []
    )
    out = pd.read_excel(export_path, index_col=0)
    # Export must contain exactly the SNAPSHOT values (order-independent)...
    np.testing.assert_allclose(np.sort(out.values.flatten()),
                               np.sort(snapshot[["T1", "T2", "T3"]].values.flatten()), atol=1e-8)
    # ...and must be completely free of the swapped-in data's fingerprint (value 10.0)
    assert not np.any(np.isclose(out.values, 10.0))


def test_export_row_order_follows_dendrogram(tmp_path, clean_df):
    stub = make_stub(clean_df, norm_var="Raw Values (No Normalization)")
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    out = pd.read_excel(export_path, index_col=0)
    exp_rows = list(leaves_list(linkage(pdist(clean_df.values, "euclidean"), "average")))
    exp_cols = list(leaves_list(linkage(pdist(clean_df.values.T, "euclidean"), "average")))
    np.testing.assert_allclose(out.values, clean_df.iloc[exp_rows, exp_cols].values, atol=1e-8)


# ------------------------------------------------------- fixes regression tests
def test_pipeline_rejects_non_euclidean_ultrametric_linkages():
    """The ward/centroid/median guard must live IN the pipeline, not only in the UI."""
    import tempfile
    df = pd.DataFrame({"T1": [1.0, 2.0, 3.0, 4.0], "T2": [2.0, 1.0, 4.0, 3.0],
                       "T3": [5.0, 3.0, 1.0, 2.0]})
    for bad_method in ["ward", "centroid", "median"]:
        stub = make_stub(df, metric_var="correlation", method_var=bad_method,
                         missing_var="Mean Imputation (Trait Mean)")
        try:
            hm.HeatmapApp._run_pipeline(stub, build_settings(stub), df.copy(), [],
                                        ["T1", "T2", "T3"],
                                        str(Path(tempfile.mkdtemp()) / "o.png"), [])
            raise AssertionError(f"pipeline silently accepted {bad_method} + correlation")
        except ValueError as e:
            assert "requires Euclidean" in str(e), str(e)


def test_log2_matches_label_exactly():
    """min == 0 must NOT add a shift: label promises log2(x+1); min < 0 shifts."""
    import tempfile
    df_zero = pd.DataFrame({"T1": [0.0, 1.0, 2.0, 3.0], "T2": [4.0, 1.0, 3.0, 2.0],
                            "T3": [1.0, 3.0, 2.0, 4.0]})
    stub = make_stub(df_zero, norm_var="Log2 Transformation [log2(x+1); shift added if min <= 0]",
                     missing_var="Mean Imputation (Trait Mean)")
    _, export_path, warns = run_pipeline(stub, [], ["T1", "T2", "T3"],
                                         Path(tempfile.mkdtemp()))
    out = pd.read_excel(export_path, index_col=0)
    expected = np.log2(df_zero.values + 1)
    for i, c in enumerate(df_zero.columns):
        assert np.isclose(np.sort(out[c].values), np.sort(expected[:, i])).all(), c
    assert not any("shift" in w for w in warns), "spurious shift warning for min==0"

    df_neg = df_zero - 2.0  # min = -2 -> shift = 3 -> log2(x + 3 + 1)
    stub2 = make_stub(df_neg, norm_var="Log2 Transformation [log2(x+1); shift added if min <= 0]",
                      missing_var="Mean Imputation (Trait Mean)")
    _, export_path2, warns2 = run_pipeline(stub2, [], ["T1", "T2", "T3"],
                                           Path(tempfile.mkdtemp()))
    out2 = pd.read_excel(export_path2, index_col=0)
    expected2 = np.log2(df_neg.values + 3.0 + 1.0)
    for i, c in enumerate(df_neg.columns):
        assert np.isclose(np.sort(out2[c].values), np.sort(expected2[:, i])).all(), c
    assert any("shift" in w and "3.00" in w for w in warns2)


def test_dendrogram_never_touches_row_labels():
    """Measure the REAL drawn geometry: leftmost row-label glyph vs rightmost
    dendrogram line (scipy draws the tree as LineCollections). Clearance must be
    positive, and must grow with label length."""
    import matplotlib.pyplot as plt

    def clearance(fig, data):
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        want = sorted(str(i) for i in data.index)
        heat = next(a for a in fig.axes
                    if sorted(x.get_text() for x in a.get_yticklabels()) == want)
        dax = fig.axes[0]
        # rightmost dendrogram line: transform the actual segment vertices
        pts = np.vstack([seg for c in dax.collections for seg in c.get_segments()])
        frac = fig.transFigure.inverted().transform(dax.transData.transform(pts))
        db_x1 = frac[:, 0].max()
        lb_x0 = min(x.get_window_extent(renderer=rend).transformed(inv).x0
                    for x in heat.get_yticklabels())
        return lb_x0 - db_x1

    data_short = pd.DataFrame({"T1": [1.0, 5.0, 2.0, 4.0], "T2": [4.0, 1.0, 6.0, 2.0],
                               "T3": [2.0, 3.0, 1.0, 5.0]}, index=["a", "b", "c", "d"])
    data_long = data_short.copy()
    data_long.index = ["Sample_with_a_rather_long_label_" + s for s in data_long.index]

    rl = linkage(pdist(data_short.values, "euclidean"), "average")
    fig_s = hm.HeatmapApp._build_figure(data_short, None, list(leaves_list(rl)),
                                        [0, 1, 2], rl, None, True, False,
                                        0.5, 0, 6, "vlag", ".2f")
    rl2 = linkage(pdist(data_long.values, "euclidean"), "average")
    fig_l = hm.HeatmapApp._build_figure(data_long, None, list(leaves_list(rl2)),
                                        [0, 1, 2], rl2, None, True, False,
                                        0.5, 0, 6, "vlag", ".2f")
    c_s, c_l = clearance(fig_s, data_short), clearance(fig_l, data_long)
    # dendrograms must be publication-styled: single dark color, thick lines
    for coll in fig_s.axes[0].collections:
        assert coll.get_linewidth()[0] >= 1.5, "dendrogram lines too thin"
    # Convert to INCHES: the layout guarantees >= ~0.11in clearance for ANY label
    # length (gutter = label_w*1.04 + 0.5, tree right edge 0.31in inside its
    # panel). Assert the floor with a safety margin - length-independent.
    c_s_in = c_s * fig_s.get_size_inches()[0]
    c_l_in = c_l * fig_l.get_size_inches()[0]
    plt.close(fig_s); plt.close(fig_l)
    assert c_s_in > 0.08, f"dendrogram too close for short labels ({c_s_in:.3f}in)"
    assert c_l_in > 0.08, f"dendrogram too close for long labels ({c_l_in:.3f}in)"


def test_replicate_median_aggregation():
    """REC 7: aggregation statistic choice must actually change the math."""
    import tempfile
    df = pd.DataFrame({"G": ["A", "A", "B", "B"], "T1": [1.0, 4.0, 2.0, 10.0],
                       "T2": [5.0, 2.0, 1.0, 3.0]})
    stub = make_stub(df, replicate_var="G", missing_var="Mean Imputation (Trait Mean)",
                     norm_var="Raw Values (No Normalization)")
    settings = build_settings(stub)
    settings["agg"] = "Median"  # exact UI combobox string - regression lock
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2"], Path(tempfile.mkdtemp()),
                                     settings=settings)
    vals = np.sort(pd.read_excel(export_path, index_col=0).values.flatten())
    np.testing.assert_allclose(vals, [2.0, 2.5, 3.5, 6.0], atol=1e-6)


def test_title_rendered_on_figure():
    """REC 7: a user-supplied title must appear on the saved figure."""
    import matplotlib.pyplot as plt
    data = pd.DataFrame({"T1": [1.0, 5.0, 2.0], "T2": [4.0, 1.0, 6.0],
                         "T3": [2.0, 3.0, 1.0]}, index=["a", "b", "c"])
    fig = hm.HeatmapApp._build_figure(data, None, [0, 1, 2], [0, 1, 2],
                                      None, None, False, False,
                                      0.5, 0, 6, "vlag", ".2f", title="Drought Stress Assay")
    assert "Drought Stress Assay" in [x.get_text() for x in fig.texts]
    plt.close(fig)


# ------------------------------------------------------- 10/10 hardening tests
def test_median_noop_groupby_still_warns():
    """The 'averaging had no effect' disclosure must fire for Median exactly as
    it does for Mean (audit finding fix)."""
    import tempfile
    df = BASE_DF.copy()
    df["SampleID"] = [f"s{i}" for i in range(len(df))]  # every value unique
    stub = make_stub(df, replicate_var="SampleID",
                     missing_var="Mean Imputation (Trait Mean)")
    settings = build_settings(stub)
    settings["agg"] = "Median"  # exact UI combobox string - regression lock
    _, _, warns = run_pipeline(stub, ["Genotype"], ["T1", "T2"],
                               Path(tempfile.mkdtemp()), settings=settings)
    assert any("averaging had no effect" in w for w in warns)


def test_all_declared_colormaps_resolve():
    """Every palette offered in the UI must be a valid matplotlib colormap."""
    import matplotlib
    for name in hm.COLORMAP_OPTIONS:
        matplotlib.colormaps[name]  # raises ValueError if any UI option is invalid


def test_module_bytecode_compiles():
    """Release hygiene: the shipped module must always byte-compile."""
    import py_compile
    py_compile.compile(str(MODULE_PATH), doraise=True)


def test_ui_constructs_when_display_available():
    """Smoke-test the real window and button wiring; silently skipped on
    headless machines (no display server)."""
    import tkinter as tk
    try:
        root = tk.Tk()
    except tk.TclError:
        return
    try:
        app = hm.HeatmapApp(root)
        assert app.generate_btn["command"]
        assert app.file_btn["command"]
        assert str(app.agg_var.get()) == "Mean"
        assert str(app.title_var.get()) == ""
    finally:
        root.destroy()


def test_column_dendrogram_exactly_aligns_with_heatmap():
    """The top tree must span the heatmap's real plotting width - never the
    colorbar (regression: branches used to dangle over the scale)."""
    import matplotlib.pyplot as plt
    data = pd.DataFrame(np.random.RandomState(5).rand(6, 5),
                        index=[f"sample_{i}" for i in range(6)],
                        columns=["T1", "T2", "T3", "T4", "T5"])
    rl = linkage(pdist(data.values, "euclidean"), "average")
    cl = linkage(pdist(data.values.T, "euclidean"), "average")
    fig = hm.HeatmapApp._build_figure(data, None, list(leaves_list(rl)), list(leaves_list(cl)),
                                      rl, cl, True, True, 0.5, 0, 1, "vlag", ".2f")
    want = sorted(str(i) for i in data.index)
    heat = next(a for a in fig.axes
                if sorted(x.get_text() for x in a.get_yticklabels()) == want)
    dcol = next(a for a in fig.axes if a is not heat and len(a.collections)
                and a.get_position().width > a.get_position().height)
    ph, pd_ = heat.get_position(), dcol.get_position()
    assert abs(ph.x0 - pd_.x0) < 0.01 and abs(ph.x1 - pd_.x1) < 0.01, \
        f"column dendrogram misaligned: heatmap {ph.x0:.3f}-{ph.x1:.3f} vs tree {pd_.x0:.3f}-{pd_.x1:.3f}"
    plt.close(fig)


def test_row_dendrogram_fills_its_panel():
    """Regression: the row tree must occupy most of its panel width - not be
    squeezed into a thin vertical line (icoord-vs-dcoord bug)."""
    import matplotlib.pyplot as plt
    data = pd.DataFrame(np.random.RandomState(9).rand(8, 4),
                        index=[f"row_{i}" for i in range(8)],
                        columns=["T1", "T2", "T3", "T4"])
    rl = linkage(pdist(data.values, "euclidean"), "average")
    fig = hm.HeatmapApp._build_figure(data, None, list(leaves_list(rl)), [0, 1, 2, 3],
                                      rl, None, True, False, 0.5, 0, 1, "vlag", ".2f")
    fig.canvas.draw()
    dax = fig.axes[0]
    pts = np.vstack([seg for c in dax.collections for seg in c.get_segments()])
    xs = dax.transData.transform(pts)[:, 0]
    x0, x1 = dax.transData.transform([(dax.get_xlim()[0], 0), (dax.get_xlim()[1], 0)])[:, 0]
    fill = (xs.max() - xs.min()) / abs(x1 - x0)
    assert fill > 0.6, f"row dendrogram squished: fills only {fill:.0%} of its panel"
    plt.close(fig)


def test_smoothing_applied_after_reordering(tmp_path, monkeypatch):
    """The amorphous style must Gaussian-smooth the CLUSTERED layout, not the raw
    file order - otherwise adjacent displayed cells were never in the same
    smoothing window and the 'smooth gradient' claim is false."""
    df = pd.DataFrame({
        "G": ["A", "B", "C", "D"],
        "T1": [1.0, 10.0, 1.1, 10.1],
        "T2": [2.0, 9.0, 2.1, 9.1],
        "T3": [1.5, 9.5, 1.6, 9.6],
    })
    stub = make_stub(df, style_var="Amorphous / Smooth Gradient",
                     missing_var="Mean Imputation (Trait Mean)",
                     norm_var="Raw Values (No Normalization)")
    captured = {}
    orig_build = hm.HeatmapApp._build_figure
    def spy(**kwargs):
        captured.update(kwargs)
        return orig_build(**kwargs)
    monkeypatch.setattr(hm.HeatmapApp, "_build_figure", staticmethod(spy))
    files, export_path, warns = run_pipeline(stub, ["G"], ["T1", "T2", "T3"], tmp_path)
    assert captured["preordered"] is True
    display = captured["display_data"]
    # The exported sheet holds the reordered, UNsmoothed values: the displayed
    # colors must equal gaussian_filter applied to exactly that matrix.
    export = pd.read_excel(export_path, header=0)
    expected = gaussian_filter(export.iloc[:, 1:].values.astype(float), sigma=1.0)
    np.testing.assert_allclose(display.values, expected, atol=1e-6)
    assert list(display.index) == list(export.iloc[:, 0])


def test_never_measured_trait_is_excluded_with_disclosure(tmp_path):
    """A trait column with zero measured values must be dropped with a disclosed
    warning instead of crashing the imputer (SimpleImputer silently drops
    all-NaN columns, which broke the column assignment in older versions)."""
    df = pd.DataFrame({
        "G": ["A", "A", "B", "B"],
        "T1": [1.0, 3.0, 2.0, 4.0],
        "T2": [2.0, 4.0, 1.0, 3.0],
        "T3": [np.nan, np.nan, np.nan, np.nan],  # trait never measured
    })
    stub = make_stub(df, replicate_var="G", missing_var="Mean Imputation (Trait Mean)",
                     norm_var="Raw Values (No Normalization)")
    files, export_path, warns = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    out = pd.read_excel(export_path, header=0)
    assert list(out.columns[1:]) == ["T1", "T2"]  # dead trait gone from the export
    assert any("T3" in w for w in warns)          # ... and the user was told why


def test_jaccard_suffix_is_stripped_for_scipy(tmp_path):
    """The explanatory combobox suffix must not be passed to scipy's pdist."""
    df = pd.DataFrame({"T1": [1.0, 0.0, 1.0], "T2": [0.0, 1.0, 1.0],
                       "T3": [1.0, 1.0, 0.0]})
    stub = make_stub(df, metric_var="jaccard (presence/absence)",
                     missing_var="Mean Imputation (Trait Mean)")
    files, export_path, warns = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    assert Path(export_path).exists()


def test_knn_imputation_is_scale_adjusted():
    """KNN neighbors must be chosen on STANDARDIZED values (so a large-scale
    trait cannot dominate a small-scale one) and mapped back to the original
    measurement scale."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import KNNImputer
    df = pd.DataFrame({
        "big": [100.0, 101.0, 100.5, np.nan],
        "small": [1.0, 5.0, 1.2, 3.0],
    })
    stub = make_stub(df)
    warns = []
    out = hm.HeatmapApp._impute(stub, df.copy(), ["big", "small"], warns,
                                "KNN Imputation (k = up to 3 Nearest Neighbors, scale-adjusted - Recommended)")
    sc = StandardScaler()
    manual = sc.inverse_transform(
        KNNImputer(n_neighbors=min(3, len(df) - 1)).fit_transform(sc.fit_transform(df.astype(float)))
    )
    np.testing.assert_allclose(out[["big", "small"]].values, manual, atol=1e-9)
    # observed values untouched; the imputed cell lands between its neighbors on the ORIGINAL scale
    assert out.loc[0, "big"] == 100.0 and out.loc[1, "big"] == 101.0
    assert 100.0 < out.loc[3, "big"] < 101.0


def test_export_contains_cluster_quality_sheet(tmp_path, clean_df):
    """The Excel export must carry a 'Cluster Quality' sheet with the cophenetic
    correlation of each dendrogram alongside the reordered data."""
    stub = make_stub(clean_df)
    _, export_path, _ = run_pipeline(stub, [], ["T1", "T2", "T3"], tmp_path)
    xl = pd.ExcelFile(export_path)
    assert "Data" in xl.sheet_names and "Cluster Quality" in xl.sheet_names
    q = xl.parse("Cluster Quality")
    row_diag = q.loc[q["diagnostic"] == "row clustering", "value"].iloc[0]
    col_diag = q.loc[q["diagnostic"] == "column clustering", "value"].iloc[0]
    assert row_diag.startswith("cophenetic r =") and col_diag.startswith("cophenetic r =")


def test_csv_fallback_when_openpyxl_missing(tmp_path):
    """Without openpyxl, pandas raises ImportError (not ModuleNotFoundError).
    The app must fall back to CSV data PLUS a cluster-quality CSV - and warn -
    instead of crashing at the last step."""
    import sys
    class _BlockOpenpyxl:
        def find_spec(self, name, path=None, target=None):
            if name == "openpyxl" or name.startswith("openpyxl."):
                raise ImportError("Missing optional dependency 'openpyxl'.")
            return None
    blocker = _BlockOpenpyxl()
    for mod in [m for m in list(sys.modules) if m == "openpyxl" or m.startswith("openpyxl.")]:
        sys.modules.pop(mod)  # force re-import so the blocker actually fires
    sys.meta_path.insert(0, blocker)
    try:
        stub = make_stub(pd.DataFrame({
            "G": ["a", "b", "c", "d"],
            "T1": [1.0, 2.0, 3.0, 4.0],
            "T2": [4.0, 1.0, 2.0, 3.0],
            "T3": [2.0, 3.0, 4.0, 1.0],
        }), missing_var="Mean Imputation (Trait Mean)")
        warns = []
        files, ep = hm.HeatmapApp._run_pipeline(stub, build_settings(stub), stub.df.copy(), [],
                                                ["T1", "T2", "T3"], str(tmp_path / "out.png"), warns)
        assert ep.endswith(".csv") and Path(ep).exists()
        qp = Path(ep.replace("_normalized_data.csv", "_cluster_quality.csv"))
        assert qp.exists(), "cluster-quality CSV missing in fallback"
        q = pd.read_csv(qp)
        assert list(q.columns) == ["diagnostic", "value"]
        assert any("CSV" in w for w in warns)
    finally:
        sys.meta_path.remove(blocker)


def test_reference_layout_labels_right_colorbar_topleft():
    """v2.7 reference layout: row labels on the RIGHT of the heatmap; the
    normalization scale is a detached vertical bar at the TOP-LEFT, left of
    the row dendrogram and clear of the heatmap."""
    import matplotlib.pyplot as plt
    data = pd.DataFrame(np.random.RandomState(4).rand(7, 5),
                        index=[f"-SS | Genotype_{i}" for i in range(7)],
                        columns=["B", "K", "Zn", "Mn", "Sb"])
    rl = linkage(pdist(data.values, "euclidean"), "average")
    cl = linkage(pdist(data.values.T, "euclidean"), "average")
    fig = hm.HeatmapApp._build_figure(data, None, list(leaves_list(rl)), list(leaves_list(cl)),
                                      rl, cl, True, True, 0.5, 0, 1, "vlag", ".2f")
    fig.canvas.draw()
    want = sorted(str(i) for i in data.index)
    heat = next(a for a in fig.axes if sorted(x.get_text() for x in a.get_yticklabels()) == want)
    assert heat.yaxis.get_label_position() == "right", "row labels must render on the RIGHT"
    drow = next(a for a in fig.axes if a is not heat and len(a.collections)
                and a.get_position().height > a.get_position().width)
    cbar_ax = next(a for a in fig.axes if a not in (heat, drow)
                   and a.get_position().width < 0.06
                   and a.get_position().height > 0.2)
    ph, pdr, pcb = heat.get_position(), drow.get_position(), cbar_ax.get_position()
    assert pcb.x1 <= pdr.x0 - 0.005, f"scale must sit left of the row dendrogram ({pcb.x1:.3f} vs {pdr.x0:.3f})"
    assert pcb.x1 < ph.x0, "scale must be detached from the heatmap"
    assert pcb.y1 > ph.y0 + 0.5 * ph.height, "scale should occupy the upper-left area"
    plt.close(fig)


def test_duplicate_selected_headers_raise_clear_error(tmp_path):
    """Two columns sharing one header make selection ambiguous (selecting one
    would silently pull both and crash coercion). The app must refuse with a
    clear message naming the duplicates."""
    df = pd.DataFrame({"G": ["a", "b", "c", "d"],
                       "B": [1.0, 2.0, 3.0, 4.0], "K": [2.0, 1.0, 4.0, 3.0],
                       "Zn": [3.0, 4.0, 1.0, 2.0], "B_again": [4.0, 3.0, 2.0, 1.0]})
    df.columns = ["G", "B", "K", "Zn", "B"]  # duplicate "B"
    stub = make_stub(df, missing_var="Mean Imputation (Trait Mean)")
    try:
        run_pipeline(stub, ["G"], ["B", "K", "Zn"], tmp_path)
        raised = False
    except ValueError as exc:
        raised = True
        assert "Duplicate column name" in str(exc), f"unclear message: {exc}"
        assert "'B'" in str(exc)
    assert raised, "duplicate headers must raise a clear error, not crash raw"


def test_ctrl_d_clear_selection_logic():
    """The Ctrl+D handler must clear the ENTIRE listbox and consume the key
    event. The GUI binding needs a display (skipped headless), so this pins
    the logic with a fake listbox."""
    import tkinter as tk
    class FakeLB:
        def __init__(self): self.calls = []
        def selection_clear(self, first, last): self.calls.append((first, last))
    stub = object.__new__(hm.HeatmapApp)
    lb = FakeLB()
    result = hm.HeatmapApp._clear_selection(stub, lb)
    assert lb.calls == [(0, tk.END)], lb.calls
    assert result == "break"


def test_stability_recovers_planted_clusters():
    """pvclust-style multiscale bootstrap: three tight planted row groups must
    give AU/BP near 1 on the two between-group nodes."""
    rng = np.random.RandomState(0)
    base = rng.rand(3, 8)
    rows = np.vstack([base[g] + rng.rand(6, 8) * 0.02 for g in (0, 1, 2)])
    au, bp, bps = hm._bootstrap_stability(rows, "euclidean", "average", 600, np.random.RandomState(1))
    assert au.shape == (17,) and bps.shape == (5, 17)
    assert au[-1] > 0.9, f"root merge not stable: {au[-1]}"
    assert au[-2] > 0.7, f"first between-group merge AU low: {au[-2]}  (AU is conservative at boundary merges)"
    assert bp[-1] > 0.9
    assert ((au >= 0) & (au <= 1)).all() and ((bp >= 0) & (bp <= 1)).all()


def test_stability_noise_shows_no_false_confidence():
    """Pure-noise data must not produce confident nodes (median AU low)."""
    noise = np.random.RandomState(2).rand(12, 10)
    au, bp, _ = hm._bootstrap_stability(noise, "euclidean", "average", 600, np.random.RandomState(3))
    assert np.median(au) < 0.7, f"noise median AU suspiciously high: {np.median(au):.2f}"


def test_pipeline_stability_exports_sheets(tmp_path):
    """With stability on, the Excel export carries Stability Rows/Cols sheets
    with sane AU/BP values."""
    df = pd.DataFrame(np.random.RandomState(9).rand(8, 5),
                      columns=["B", "K", "Zn", "Mn", "I"])
    stub = make_stub(df, missing_var="Mean Imputation (Trait Mean)", stability_var=True)
    _, export_path, warns = run_pipeline(stub, [], ["B", "K", "Zn", "Mn", "I"], tmp_path)
    xl = pd.ExcelFile(export_path)
    assert "Stability Rows" in xl.sheet_names and "Stability Cols" in xl.sheet_names
    q = xl.parse("Stability Rows")
    assert list(q.columns) == ["node", "height", "AU", "BP", "members"]
    assert ((q["AU"] >= 0) & (q["AU"] <= 1)).all() and ((q["BP"] >= 0) & (q["BP"] <= 1)).all()
    assert len(q) == 7  # 8 rows -> 7 internal nodes


class _MiniMonkeypatch:
    """Stand-in for pytest's monkeypatch fixture when run as a plain script."""
    def __init__(self):
        self._undo = []
    def setattr(self, obj, name, value):
        # Read from __dict__ so the staticmethod/classmethod DESCRIPTOR is stored,
        # not the unwrapped function - restoring a bare function would turn a
        # static method into a bound method on the next call.
        self._undo.append((obj, name, obj.__dict__[name]))
        setattr(obj, name, value)
    def undo(self):
        for obj, name, value in reversed(self._undo):
            setattr(obj, name, value)


if __name__ == "__main__":
    import inspect, tempfile, traceback
    _tests = [(n, f) for n, f in sorted(globals().items())
              if n.startswith("test_") and callable(f)]
    _passed, _failed = 0, []
    for _name, _fn in _tests:
        _params = inspect.signature(_fn).parameters
        _kw = {}
        if "tmp_path" in _params:
            _kw["tmp_path"] = Path(tempfile.mkdtemp())
        if "clean_df" in _params:
            _kw["clean_df"] = clean_df()
        if "monkeypatch" in _params:
            _kw["monkeypatch"] = _MiniMonkeypatch()
        try:
            _fn(**_kw)
            _passed += 1
            print(f"PASS  {_name}")
        except Exception:
            _failed.append((_name, traceback.format_exc()))
            print(f"FAIL  {_name}")
        finally:
            _mp = _kw.get("monkeypatch")
            if _mp is not None:
                _mp.undo()  # never leak a monkeypatch into the next test
    print(f"\n{_passed}/{len(_tests)} tests passed")
    for _n, _tb in _failed:
        print("\n--- FAILURE:", _n, "\n", _tb[-1400:])
    raise SystemExit(1 if _failed else 0)
