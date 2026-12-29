import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import threading
import queue
import warnings

import pandas as pd
import seaborn as sns
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib
from scipy.ndimage import gaussian_filter
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram, cophenet
from scipy.stats import norm
from scipy.spatial.distance import pdist
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler



COLORMAP_OPTIONS = [
    "vlag", "coolwarm", "RdBu", "seismic", "Spectral", "RdYlBu", "BrBG", "PiYG",
    "PRGn", "PuOr", "RdGy", "RdYlGn", "viridis", "plasma", "inferno", "magma",
    "cividis", "turbo", "mako", "rocket", "flare", "crest", "YlGnBu", "YlOrRd",
    "Blues", "Greens", "Reds", "Purples", "OrRd", "BuPu", "GnBu", "Greys"
]


def _leaf_masks(linkage_mat, n_leaves):
    """Bitmask of member leaves for every internal node (aligned with rows)."""
    masks = [1 << i for i in range(n_leaves)]
    node_masks = []
    for row in linkage_mat:
        m = masks[int(row[0])] | masks[int(row[1])]
        masks.append(m)
        node_masks.append(m)
    return node_masks


def _node_ys(linkage_mat, n_leaves, leaf_order):
    """Coordinate of every internal node, in scipy dendrogram units.

    scipy.dendrogram places leaves at 10*pos + 5 (pitch 10), NOT at pos -
    node coordinates must use the same convention or every label lands
    bunched in the corner of the panel."""
    ys = [10.0 * pos + 5.0 for pos in range(n_leaves)]
    ys = ys + [0.0] * (n_leaves - 1)
    for i, row in enumerate(linkage_mat):
        ys[n_leaves + i] = 0.5 * (ys[int(row[0])] + ys[int(row[1])])
    return ys[n_leaves:]


def _bootstrap_stability(values, metric, method, nboot_total, rng):
    """pvclust-style multiscale bootstrap (Shimodaira, 2002).

    Resamples the FEATURE dimension with replacement at several scales,
    re-clusters the items, and scores every node of the original tree:
      BP(c) = fraction of replicates at scale c where the node's exact leaf
              set appears as a clade; BP = BP(1).
      AU    = Phi(psi(-1)) where psi is the quadratic probit fit of BP(c)
              over scales - the approximately-unbiased p-value.
    Returns (au, bp, bp_by_scale), each aligned with the rows of the
    linkage matrix of the full data.
    """
    n_items, n_feat = values.shape
    if n_items < 3 or n_feat < 3:
        raise ValueError("stability needs at least 3 items and 3 features")
    full_linkage = linkage(pdist(values, metric=metric), method=method)
    full_masks = _leaf_masks(full_linkage, n_items)
    n_nodes = n_items - 1
    scales = np.array([0.5, 0.75, 1.0, 1.25, 1.5])
    reps = max(20, int(nboot_total) // len(scales))
    bp_by_scale = np.zeros((len(scales), n_nodes))
    for si, c in enumerate(scales):
        m = max(3, int(round(c * n_feat)))
        hits = np.zeros(n_nodes)
        for _ in range(reps):
            cols = rng.randint(0, n_feat, size=m)
            boot_linkage = linkage(pdist(values[:, cols], metric=metric), method=method)
            boot_masks = set(_leaf_masks(boot_linkage, n_items))
            for k, mk in enumerate(full_masks):
                if mk in boot_masks:
                    hits[k] += 1
        bp_by_scale[si] = (hits + 0.5) / (reps + 1.0)
    bp = bp_by_scale[list(scales).index(1.0)]
    z = norm.ppf(np.clip(bp_by_scale, 1e-6, 1.0 - 1e-6))
    coef = np.polyfit(scales, z, 2)            # y is (n_scales, n_nodes) -> coef (3, n_nodes)
    psi_neg1 = coef[0] - coef[1] + coef[2]     # quadratic at c = -1
    au = norm.cdf(psi_neg1)
    return np.clip(au, 0.0, 1.0), np.clip(bp, 0.0, 1.0), bp_by_scale


def _declutter(texts, ax, axis, toward=1, min_gap_px=2.0):
    """Collision-free label packing in ONE pass, in display-pixel space.

    Sorts labels along `axis` by DISPLAY position and walks from each one's
    natural position toward the panel edge `toward` (+1 = increasing display
    coordinate, -1 = decreasing), forcing a minimum pixel gap between
    consecutive bounding boxes (box packing - one pass, guaranteed). The
    axis limit is expanded on the walked-to side WITHOUT min/max
    normalization, which would silently un-invert an inverted axis
    (the row dendrogram's x-axis is inverted). ax.transData handles the
    inversion; the walk never touches the other coordinate, so each label
    stays tied to its node's row/column.
    """
    if not texts:
        return
    fig = ax.get_figure()
    col = 1 if axis == "y" else 0
    trans = ax.transData
    inv = trans.inverted()

    def walk():
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        centers = [trans.transform(t.get_position())[col] for t in texts]
        sizes = [(t.get_window_extent(renderer=rend).height if axis == "y"
                  else t.get_window_extent(renderer=rend).width) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: centers[i],
                       reverse=(toward < 0))
        prev_edge = None
        extreme = None
        for i in order:
            size = sizes[i]
            c = centers[i]
            if toward > 0:
                bottom = c - size / 2.0
                if prev_edge is not None and bottom < prev_edge + min_gap_px:
                    bottom = prev_edge + min_gap_px
                new_c = bottom + size / 2.0
                prev_edge = bottom + size
                extreme = prev_edge if extreme is None else max(extreme, prev_edge)
            else:
                top = c + size / 2.0
                if prev_edge is not None and top > prev_edge - min_gap_px:
                    top = prev_edge - min_gap_px
                new_c = top - size / 2.0
                prev_edge = top - size
                extreme = prev_edge if extreme is None else min(extreme, prev_edge)
            p = list(texts[i].get_position())
            q = list(trans.transform(p))
            q[col] = new_c
            texts[i].set_position(tuple(inv.transform(q)))
        return extreme

    def expand_to_fit(extreme):
        ax_px = ax.get_window_extent()
        hi_px = ax_px.height if axis == "y" else ax_px.width
        lim_lo, lim_hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
        rng = lim_hi - lim_lo
        if abs(rng) < 1e-12:
            return
        if toward > 0 and extreme is not None and extreme > hi_px:
            extra_frac = (extreme - hi_px) / max(hi_px, 1e-9) + 0.03
            new_lim = lim_lo + rng * (1.0 + extra_frac)
        elif toward < 0 and extreme is not None and extreme < 0.0:
            extra_frac = (0.0 - extreme) / max(hi_px, 1e-9) + 0.03
            new_lim = lim_lo - rng * extra_frac
        else:
            return
        if axis == "y":
            ax.set_ylim(lim_lo, new_lim) if toward > 0 else ax.set_ylim(new_lim, lim_hi)
        else:
            ax.set_xlim(lim_lo, new_lim) if toward > 0 else ax.set_xlim(new_lim, lim_hi)

    original = [t.get_position() for t in texts]
    expand_to_fit(walk())          # measure the stack, grow the axis once
    for t, p in zip(texts, original):
        t.set_position(p)          # reset to natural positions
    walk()                         # final packing in the final geometry


def _stability_sheet(stab, linkage_mat, names):
    """DataFrame describing every node: height, AU, BP, member labels."""
    au_arr, bp_arr = stab
    masks = _leaf_masks(linkage_mat, len(names))
    rows = []
    for k, h in enumerate(linkage_mat[:, 2]):
        members = ", ".join(str(names[i]) for i in range(len(names)) if (masks[k] >> i) & 1)
        rows.append((k + 1, round(float(h), 4), round(float(au_arr[k]), 4),
                     round(float(bp_arr[k]), 4), members))
    return pd.DataFrame(rows, columns=["node", "height", "AU", "BP", "members"])


class HeatmapApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Comprehensive Clustering & Heatmap Analyzer v3.3")
        self.df = None

        # --- Worker communication ---
        self._queue = queue.Queue()
        self._worker_running = False

        # --- UI Variables ---
        self.norm_var = tk.StringVar(value="Z-score (Standardized per Trait)")
        self.metric_var = tk.StringVar(value="euclidean")
        self.method_var = tk.StringVar(value="average")
        self.axis_var = tk.StringVar(value="Both")
        self.display_var = tk.StringVar(value="Color Representation Only")
        self.cmap_var = tk.StringVar(value="vlag")
        self.missing_var = tk.StringVar(value="KNN Imputation (k = up to 3 Nearest Neighbors, scale-adjusted - Recommended)")
        self.style_var = tk.StringVar(value="Standard Discrete Grid")
        self.sigma_var = tk.DoubleVar(value=1.0)
        self.stability_var = tk.BooleanVar(value=False)
        self.replicate_var = tk.StringVar(value="None")
        self.agg_var = tk.StringVar(value="Mean")
        self.title_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Ready")

        self.setup_ui()

    def setup_ui(self):
        # 1. File Selection
        frame_file = tk.Frame(self.root, pady=5)
        frame_file.pack(fill="x", padx=10)
        self.file_btn = tk.Button(frame_file, text="Select Data File", command=self.load_file)
        self.file_btn.pack(side="left")
        self.file_label = tk.Label(frame_file, text="No file selected")
        self.file_label.pack(side="left", padx=10)

        # 2. Dual Selection Frames
        frame_lists = tk.Frame(self.root)
        frame_lists.pack(fill="both", expand=True, padx=10, pady=5)

        # 2A. Metadata (Row Labels)
        frame_meta = tk.LabelFrame(frame_lists, text="1. Select Row Labels (Metadata)  -  Ctrl+D: clear selection", pady=5, padx=5)
        frame_meta.pack(side="left", fill="both", expand=True, padx=(0, 5))
        scroll_meta = tk.Scrollbar(frame_meta)
        scroll_meta.pack(side="right", fill="y")
        self.meta_listbox = tk.Listbox(frame_meta, selectmode="multiple", yscrollcommand=scroll_meta.set, height=6, exportselection=False)
        self.meta_listbox.pack(fill="both", expand=True)
        scroll_meta.config(command=self.meta_listbox.yview)
        self.meta_listbox.bind("<Control-d>", lambda _e: self._clear_selection(self.meta_listbox))
        self.meta_listbox.bind("<Control-D>", lambda _e: self._clear_selection(self.meta_listbox))

        # 2B. Factors (Numeric Data to Cluster)
        frame_factors = tk.LabelFrame(frame_lists, text="2. Select Data to Cluster  -  Ctrl+D: clear selection", pady=5, padx=5)
        frame_factors.pack(side="right", fill="both", expand=True, padx=(5, 0))
        scroll_factors = tk.Scrollbar(frame_factors)
        scroll_factors.pack(side="right", fill="y")
        self.factor_listbox = tk.Listbox(frame_factors, selectmode="multiple", yscrollcommand=scroll_factors.set, height=6, exportselection=False)
        self.factor_listbox.pack(fill="both", expand=True)
        scroll_factors.config(command=self.factor_listbox.yview)
        self.factor_listbox.bind("<Control-d>", lambda _e: self._clear_selection(self.factor_listbox))
        self.factor_listbox.bind("<Control-D>", lambda _e: self._clear_selection(self.factor_listbox))

        # 3. Dropdowns Frame
        frame_options = tk.Frame(self.root, pady=5)
        frame_options.pack(fill="x", padx=10)

        row_idx = 0
        def add_option(label, widget):
            nonlocal row_idx
            tk.Label(frame_options, text=label).grid(row=row_idx, column=0, sticky="w", pady=2)
            widget.grid(row=row_idx, column=1, padx=5, pady=2, sticky="w")
            row_idx += 1

        missing_menu = ttk.Combobox(frame_options, textvariable=self.missing_var, width=45,
                                    values=[
                                        "KNN Imputation (k = up to 3 Nearest Neighbors, scale-adjusted - Recommended)",
                                        "Mean Imputation (Trait Mean)",
                                        "Median Imputation (Trait Median)",
                                        "Zero Fill (Replace NaNs with 0)",
                                        "Drop Incomplete Rows"
                                    ], state="readonly")
        add_option("Missing Data Handling:", missing_menu)

        norm_menu = ttk.Combobox(frame_options, textvariable=self.norm_var, width=45,
                                 values=[
                                     "Z-score (Standardized per Trait)",
                                     "Min-Max Scaling (0 to 1)",
                                     "Robust Scaling (Median & IQR)",
                                     "Max Absolute Scaling (-1 to 1)",
                                     "Mean Centering (Trait - Mean)",
                                     "Percentage of Max (% of Trait Max)",
                                     "Log2 Transformation [log2(x+1); shift added if min <= 0]",
                                     "Raw Values (No Normalization)"
                                 ], state="readonly")
        add_option("Trait Normalization:", norm_menu)

        cmap_menu = ttk.Combobox(frame_options, textvariable=self.cmap_var, values=COLORMAP_OPTIONS, state="readonly", width=45)
        add_option("Color Palette:", cmap_menu)

        style_menu = ttk.Combobox(frame_options, textvariable=self.style_var, width=45,
                                  values=[
                                      "Standard Discrete Grid",
                                      "Amorphous / Smooth Gradient",
                                      "Generate Both Styles"
                                  ], state="readonly")
        add_option("Heatmap Visual Style:", style_menu)

        sigma_menu = ttk.Combobox(frame_options, textvariable=self.sigma_var, width=45,
                                  values=[0.5, 0.8, 1.0, 1.2, 1.5, 2.0], state="readonly")
        add_option("Smooth Intensity (Sigma):", sigma_menu)

        chk_stability = ttk.Checkbutton(
            frame_options,
            text="Cluster stability (AU red / BP green on dendrograms; 1000 multiscale bootstraps)",
            variable=self.stability_var)
        add_option("Bootstrap Stability:", chk_stability)

        metric_menu = ttk.Combobox(frame_options, textvariable=self.metric_var, values=["euclidean", "correlation", "cityblock", "cosine", "jaccard (presence/absence)", "chebyshev"], state="readonly", width=45)
        add_option("Distance Metric:", metric_menu)

        method_menu = ttk.Combobox(frame_options, textvariable=self.method_var, values=["average", "ward", "complete", "single", "centroid", "median", "weighted"], state="readonly", width=45)
        add_option("Clustering Linkage:", method_menu)

        axis_menu = ttk.Combobox(frame_options, textvariable=self.axis_var, values=["Both", "Rows Only", "Columns Only", "None"], state="readonly", width=45)
        add_option("Cluster Axis:", axis_menu)

        display_menu = ttk.Combobox(frame_options, textvariable=self.display_var, width=45,
                                    values=[
                                        "Both (Generate Separate Plots)",
                                        "Show Numerical Values on Heatmap",
                                        "Color Representation Only"
                                    ], state="readonly")
        add_option("Cell Display Mode:", display_menu)

        self.replicate_menu = ttk.Combobox(frame_options, textvariable=self.replicate_var, state="readonly", width=45)
        self.replicate_menu['values'] = ["None"]
        add_option("Average Replicates By:", self.replicate_menu)

        agg_menu = ttk.Combobox(frame_options, textvariable=self.agg_var, width=45,
                                values=["Mean", "Median"], state="readonly")
        add_option("Replicate Aggregation:", agg_menu)

        title_entry = ttk.Entry(frame_options, textvariable=self.title_var, width=48)
        add_option("Figure Title (optional):", title_entry)

        # 4. Generate Button
        self.generate_btn = tk.Button(self.root, text="Create and Save Heatmap Image", command=self.plot_heatmap, bg="lightgreen", font=("Arial", 10, "bold"))
        self.generate_btn.pack(pady=15)

        # 5. Status bar
        tk.Label(self.root, textvariable=self.status_var, anchor="w", relief="sunken", padx=5).pack(fill="x", side="bottom")

    def load_file(self):
        filepath = filedialog.askopenfilename(parent=self.root, filetypes=[("CSV Files", "*.csv"), ("Excel Files", "*.xlsx;*.xls")])
        if not filepath:
            return

        try:
            if filepath.endswith('.csv'):
                self.df = pd.read_csv(filepath)
            else:
                self.df = pd.read_excel(filepath)

            self.file_label.config(text=os.path.basename(filepath))

            self.meta_listbox.delete(0, tk.END)
            self.factor_listbox.delete(0, tk.END)

            columns = list(self.df.columns)
            for col in columns:
                self.meta_listbox.insert(tk.END, col)
                self.factor_listbox.insert(tk.END, col)

            self.replicate_menu['values'] = ["None", "Combined Metadata Labels"] + columns
            self.replicate_var.set("None")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load file:\n{e}", parent=self.root)

    # ------------------------------------------------------------------
    # Main-thread orchestration (all tkinter calls stay here)
    # ------------------------------------------------------------------
    def _clear_selection(self, listbox):
        """Ctrl+D: clear all selections in a multi-select listbox."""
        listbox.selection_clear(0, tk.END)
        return "break"

    def plot_heatmap(self):
        if self._worker_running:
            return

        if self.df is None:
            messagebox.showwarning("Warning", "Please select a data file first.", parent=self.root)
            return

        meta_indices = self.meta_listbox.curselection()
        factor_indices = self.factor_listbox.curselection()

        if not factor_indices:
            messagebox.showwarning("Warning", "Please select data to cluster.", parent=self.root)
            return

        chosen_metric = self.metric_var.get().split(" ")[0]  # strip explanatory suffix, e.g. "jaccard (...)"
        if self.method_var.get() in ["ward", "centroid", "median"] and chosen_metric != "euclidean":
            messagebox.showerror("Scientific Error", f"The '{self.method_var.get()}' linkage method mathematically requires Euclidean distance.", parent=self.root)
            return

        meta_cols = [self.meta_listbox.get(i) for i in meta_indices]
        factor_cols = [self.factor_listbox.get(i) for i in factor_indices]

        save_img_path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("PDF File", "*.pdf")],
            title="Save Heatmap Image As"
        )
        if not save_img_path:
            return

        # Snapshot the data AND all settings NOW: the worker must never read
        # self.df or the UI variables, which load_file() or the user could
        # change while the worker is running.
        df_snapshot = self.df.copy()
        settings = {
            "norm": self.norm_var.get(),
            "metric": self.metric_var.get(),
            "method": self.method_var.get(),
            "axis": self.axis_var.get(),
            "display": self.display_var.get(),
            "cmap": self.cmap_var.get(),
            "missing": self.missing_var.get(),
            "style": self.style_var.get(),
            "sigma": self.sigma_var.get(),
            "stability": self.stability_var.get(),
            "replicate": self.replicate_var.get(),
            "agg": self.agg_var.get(),
            "title": self.title_var.get(),
        }

        self._worker_running = True
        self.generate_btn.config(state="disabled")
        self.file_btn.config(state="disabled")
        self.status_var.set("Processing... (clustering may take a while)")
        threading.Thread(target=self._pipeline_worker,
                         args=(settings, df_snapshot, meta_cols, factor_cols, save_img_path),
                         daemon=True).start()
        self.root.after(100, self._poll_queue)

    def _restore_ui(self):
        self._worker_running = False
        try:
            self.generate_btn.config(state="normal")
            self.file_btn.config(state="normal")
            self.status_var.set("Ready")
        except tk.TclError:
            pass  # window was closed while the worker was running

    def _reschedule_poll(self):
        try:
            self.root.after(100, self._poll_queue)
        except tk.TclError:
            pass  # window was closed while the worker was running

    def _poll_queue(self):
        try:
            kind, payload = self._queue.get_nowait()
        except queue.Empty:
            self._reschedule_poll()
            return

        if kind == "status":
            try:
                self.status_var.set(payload)
            except tk.TclError:
                return
            self._reschedule_poll()
        elif kind == "error":
            self._restore_ui()
            try:
                messagebox.showerror("Execution Error", f"Failed to generate the heatmap. Details:\n{payload}", parent=self.root)
            except tk.TclError:
                pass
        elif kind == "success":
            self._restore_ui()
            files_saved, export_path, warning_msgs = payload
            try:
                if warning_msgs:
                    messagebox.showwarning(
                        "Completed with warnings",
                        "The heatmap was created, but the following issues were raised:\n\n" + "\n".join(warning_msgs),
                        parent=self.root
                    )
                messagebox.showinfo(
                    "Success",
                    "Heatmap successfully created!\n\nImages saved to:\n" + "\n".join(files_saved) +
                    f"\n\nReordered data saved to:\n{export_path}",
                    parent=self.root
                )
            except tk.TclError:
                pass

    # ------------------------------------------------------------------
    # Worker thread: the full scientific pipeline + rendering
    # ------------------------------------------------------------------
    def _pipeline_worker(self, settings, df_snapshot, meta_cols, factor_cols, save_img_path):
        warning_msgs = []
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                files_saved, export_path = self._run_pipeline(
                    settings, df_snapshot, meta_cols, factor_cols, save_img_path, warning_msgs
                )
            for w in caught:
                msg = f"{w.category.__name__}: {w.message}"
                if msg not in warning_msgs:
                    warning_msgs.append(msg)
            warning_msgs = warning_msgs[:15]
            self._queue.put(("success", (files_saved, export_path, warning_msgs)))
        except Exception as e:
            self._queue.put(("error", str(e)))

    def _impute(self, frame, cols, warning_msgs, missing_choice):
        """Apply the chosen missing-data strategy to `cols` of `frame`."""
        # Hardening: a trait that was never measured (all-NaN column) carries no
        # information. SimpleImputer would silently DROP such a column and the
        # assignment below would then crash on a shape mismatch - detect it up
        # front and disclose it instead.
        all_nan = [c for c in cols if frame[c].isna().all()]
        if all_nan:
            frame = frame.drop(columns=all_nan)
            warning_msgs.append(
                f"Column(s) {all_nan} contained no measured values at this stage and were excluded "
                f"(a trait that was never measured cannot be imputed)."
            )
            cols = [c for c in cols if c not in all_nan]
            if not cols:
                return frame

        if missing_choice.startswith("Drop"):
            out = frame.dropna(subset=cols)
            n_dropped = len(frame) - len(out)
            if n_dropped:
                warning_msgs.append(
                    f"{n_dropped} row(s) dropped because they contained missing values (Drop Incomplete Rows)."
                )
            return out

        def _simple(strategy):
            out = frame.copy()
            out[cols] = SimpleImputer(strategy=strategy).fit_transform(out[cols])
            return out

        if missing_choice.startswith("KNN"):
            if len(frame) >= 2:
                n_neighbors = min(3, max(1, len(frame) - 1))
                out = frame.copy()
                # Neighbors must be chosen on a COMPARABLE scale: compute KNN
                # distances on standardized values (so large-magnitude traits do
                # not dominate small-magnitude ones), then map the imputed
                # values back to the original measurement scale.
                scaler = StandardScaler()
                scaled = scaler.fit_transform(out[cols])
                imputed_scaled = KNNImputer(n_neighbors=n_neighbors).fit_transform(scaled)
                out[cols] = scaler.inverse_transform(imputed_scaled)
                return out
            warning_msgs.append("KNN imputation requires at least 2 rows; fell back to mean imputation.")
            return _simple("mean")
        elif missing_choice.startswith("Mean"):
            return _simple("mean")
        elif missing_choice.startswith("Median"):
            return _simple("median")
        elif missing_choice.startswith("Zero"):
            out = frame.copy()
            out[cols] = out[cols].fillna(0.0)
            return out
        warning_msgs.append(f"Unknown missing-data strategy '{missing_choice}'; values were left unchanged.")
        return frame

    def _run_pipeline(self, settings, df_snapshot, meta_cols, factor_cols, save_img_path, warning_msgs):
        # The combobox may carry an explanatory suffix (e.g. "jaccard (presence/absence)");
        # scipy only knows the bare metric name.
        metric = settings["metric"].split(" ")[0]
        method = settings["method"]
        if method in ("ward", "centroid", "median") and metric != "euclidean":
            raise ValueError(
                f"The '{method}' linkage method mathematically requires Euclidean distance "
                f"(got metric='{metric}')."
            )

        working_df = df_snapshot.copy()

        if meta_cols:
            working_df['Combined_Label'] = working_df[meta_cols].astype(str).agg(' | '.join, axis=1)
            working_df.set_index('Combined_Label', inplace=True)

        # Input validation: duplicate headers make selection ambiguous (selecting
        # one "B" would silently pull BOTH B columns and crash the coercion below
        # with a raw pandas error). Refuse with a clear message instead.
        dupes = sorted(set(working_df.columns[working_df.columns.duplicated()]) &
                       (set(factor_cols) | set(meta_cols)))
        if dupes:
            raise ValueError(
                f"Duplicate column name(s) detected: {dupes}. Two columns share the same "
                "header, so the app cannot tell them apart. Please rename them in your file."
            )

        working_df[factor_cols] = working_df[factor_cols].apply(pd.to_numeric, errors='coerce')

        # Drop completely empty columns (e.g. text columns selected by mistake)
        empty_cols = [col for col in factor_cols if working_df[col].isna().all()]
        if empty_cols:
            working_df.drop(columns=empty_cols, inplace=True, errors='ignore')
            factor_cols = [col for col in factor_cols if col not in empty_cols]
            warning_msgs.append(
                f"Column(s) {empty_cols} excluded: no numeric data (text or empty columns cannot be clustered)."
            )

        if not factor_cols:
            raise ValueError("None of the selected factors contain valid numeric data. Please check your data.")

        # Replicate key must not also be clustered data
        rep_choice = settings["replicate"]
        if rep_choice != "None" and rep_choice in factor_cols:
            factor_cols = [c for c in factor_cols if c != rep_choice]
            warning_msgs.append(
                f"Column '{rep_choice}' was selected as BOTH data and replicate key; it was removed from the clustered data."
            )

        self._queue.put(("status", "Step 1/5 - Imputing missing values..."))
        working_df = self._impute(working_df, factor_cols, warning_msgs, settings["missing"])
        # _impute may have excluded traits that were never measured; keep the list in sync.
        factor_cols = [c for c in factor_cols if c in working_df.columns]
        if not factor_cols:
            raise ValueError("None of the selected factors contain valid numeric data. Please check your data.")

        plot_data = working_df[factor_cols].copy()

        # 1. REPLICATE AVERAGING FIRST
        self._queue.put(("status", "Step 2/5 - Averaging replicates..."))
        agg_func = str(settings.get("agg", "mean")).lower()  # UI sends "Mean"/"Median"; agg() needs lowercase
        if rep_choice == "Combined Metadata Labels":
            if not meta_cols:
                raise ValueError("Please select Row Labels (Metadata) to use 'Combined Metadata Labels' for averaging.")
            plot_data = working_df.groupby(level='Combined_Label')[factor_cols].agg(agg_func)
        elif rep_choice != "None":
            plot_data = working_df.groupby(rep_choice)[factor_cols].agg(agg_func)

        if rep_choice != "None" and len(plot_data) == len(working_df):
            warning_msgs.append(
                f"Replicate key '{rep_choice}' has all-unique values - averaging had no effect."
            )

        # Aggregation can introduce new NaN gaps (e.g. a group where a trait was
        # never measured). Re-apply the chosen strategy instead of silently
        # inventing zeros.
        self._queue.put(("status", "Step 3/5 - Imputing post-aggregation gaps..."))
        plot_data = self._impute(plot_data, list(plot_data.columns), warning_msgs, settings["missing"])

        # 2. NORMALIZATION SECOND
        self._queue.put(("status", "Step 4/5 - Normalizing traits..."))
        norm_choice = settings["norm"]
        if norm_choice.startswith("Z-score"):
            scaler = StandardScaler()
            plot_data = pd.DataFrame(scaler.fit_transform(plot_data), columns=plot_data.columns, index=plot_data.index)
        elif norm_choice.startswith("Min-Max"):
            scaler = MinMaxScaler()
            plot_data = pd.DataFrame(scaler.fit_transform(plot_data), columns=plot_data.columns, index=plot_data.index)
        elif norm_choice.startswith("Robust"):
            scaler = RobustScaler()
            plot_data = pd.DataFrame(scaler.fit_transform(plot_data), columns=plot_data.columns, index=plot_data.index)
        elif norm_choice.startswith("Max Absolute"):
            scaler = MaxAbsScaler()
            plot_data = pd.DataFrame(scaler.fit_transform(plot_data), columns=plot_data.columns, index=plot_data.index)
        elif norm_choice.startswith("Mean Centering"):
            plot_data = plot_data - plot_data.mean()
        elif norm_choice.startswith("Percentage"):
            max_vals = plot_data.max().replace(0, 1)
            plot_data = (plot_data / max_vals) * 100.0
        elif norm_choice.startswith("Log2"):
            min_val = plot_data.min().min()
            shift = abs(min_val) + 1.0 if min_val < 0 else 0.0
            if shift > 0:
                warning_msgs.append(f"Log2: data contained negatives; a shift of {shift:.2f} was added before log2(x+1).")
            log_vals = np.log2(plot_data + shift + 1.0)
            plot_data = pd.DataFrame(log_vals, index=plot_data.index, columns=plot_data.columns)

        # Post-aggregation validation. Any STILL-missing cell is disclosed to the
        # user before the last-resort zero fill - never silently.
        plot_data = plot_data.dropna(how='all')
        if plot_data.isna().any().any():
            nan_cells = [(str(idx), str(col)) for idx, row in plot_data.iterrows() for col, v in row.items() if pd.isna(v)]
            sample = "; ".join(f"{c} @ {r}" for r, c in nan_cells[:10])
            more = f" ... and {len(nan_cells) - 10} more" if len(nan_cells) > 10 else ""
            warning_msgs.append(
                f"{len(nan_cells)} value(s) could not be imputed and were set to 0: {sample}{more}. "
                f"Consider a different missing-data strategy."
            )
            plot_data = plot_data.fillna(0.0)

        if plot_data.empty or plot_data.shape[0] < 2 or plot_data.shape[1] < 2:
            raise ValueError("Not enough valid numeric data to cluster after aggregation. You need at least 2 rows and 2 columns.")

        # Guard: correlation/cosine distances are undefined for zero-variance rows/columns
        if metric in ("correlation", "cosine"):
            const_cols = [c for c in plot_data.columns if plot_data[c].nunique(dropna=False) <= 1]
            const_rows = [str(i) for i in plot_data.index[plot_data.nunique(axis=1, dropna=False) <= 1]]
            if const_cols or const_rows:
                raise ValueError(
                    f"Distance metric '{metric}' is mathematically undefined for constant (zero-variance) rows/columns. "
                    f"Offending columns: {const_cols or 'none'}; offending rows: {const_rows or 'none'}. "
                    f"Remove them or choose a different metric."
                )

        axis_choice = settings["axis"]
        row_cluster = axis_choice in ["Both", "Rows Only"]
        col_cluster = axis_choice in ["Both", "Columns Only"]

        display_mode = settings["display"]
        annot_settings = [False, True] if display_mode == "Both (Generate Separate Plots)" else [display_mode == "Show Numerical Values on Heatmap"]

        visual_style = settings["style"]
        style_tasks = [False, True] if visual_style == "Generate Both Styles" else [visual_style == "Amorphous / Smooth Gradient"]
        smooth_sigma = settings["sigma"]

        fmt_str = ".1f" if norm_choice.startswith("Percentage") else ".2f"

        # 3. CLUSTER ONCE - same algorithm sns.clustermap uses internally
        #    (scipy linkage on the same distances), so results are identical,
        #    but computed a single time and reused for export and rendering.
        self._queue.put(("status", "Step 5/5 - Clustering and rendering..."))
        row_dists = pdist(plot_data.values, metric=metric) if row_cluster else None
        col_dists = pdist(plot_data.values.T, metric=metric) if col_cluster else None
        # Generic guard: ANY metric can yield non-finite distances
        # (e.g. jaccard with all-zero rows) - fail with a clear message.
        if row_dists is not None and not np.isfinite(row_dists).all():
            raise ValueError(
                f"Distance metric '{metric}' produced non-finite row distances "
                f"(e.g. all-zero rows with 'jaccard'). Use 'euclidean'/'cityblock' or remove the offending rows."
            )
        if col_dists is not None and not np.isfinite(col_dists).all():
            raise ValueError(
                f"Distance metric '{metric}' produced non-finite column distances "
                f"(e.g. all-zero columns with 'jaccard'). Use 'euclidean'/'cityblock' or remove the offending columns."
            )
        row_linkage = linkage(row_dists, method=method) if row_cluster else None
        col_linkage = linkage(col_dists, method=method) if col_cluster else None

        row_order = list(leaves_list(row_linkage)) if row_cluster else list(range(plot_data.shape[0]))
        col_order = list(leaves_list(col_linkage)) if col_cluster else list(range(plot_data.shape[1]))

        # Reordered data export - computed ONCE, before rendering
        export_df = plot_data.iloc[row_order, col_order].copy()

        # Fixed color scale from the original (post-normalization) data
        vmin = float(plot_data.min().min())
        vmax = float(plot_data.max().max())

        from datetime import date
        caption = (f"{settings['norm']}  |  metric: {settings['metric']}  |  linkage: {settings['method']}  |  "
                   f"missing data: {settings['missing']}  |  generated {date.today().isoformat()}")
        # Cluster-quality disclosure: how faithfully each dendrogram preserves the
        # pairwise distances it was built from (1.0 = perfect preservation).
        # Computed ONCE here; reused for the figure caption and the Excel export.
        row_coph = col_coph = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # degenerate tiny trees can divide by zero
            if row_cluster:
                r_val, _ = cophenet(row_linkage, row_dists)
                if np.isfinite(r_val):
                    row_coph = float(r_val)
            if col_cluster:
                c_val, _ = cophenet(col_linkage, col_dists)
                if np.isfinite(c_val):
                    col_coph = float(c_val)
        coph_bits = []
        if row_coph is not None:
            coph_bits.append(f"row-tree cophenetic r = {row_coph:.3f}")
        if col_coph is not None:
            coph_bits.append(f"col-tree cophenetic r = {col_coph:.3f}")
        if coph_bits:
            caption += "  |  " + "; ".join(coph_bits)

        # --- Cluster stability (pvclust-style multiscale bootstrap) ---
        row_stab = col_stab = None
        if settings.get("stability"):
            rng = np.random.RandomState(20261209)  # fixed seed: reproducible runs
            self._queue.put(("status", "Computing bootstrap stability (1000 multiscale replicates)..."))
            if row_cluster:
                try:
                    au_r, bp_r, _ = _bootstrap_stability(plot_data.values, metric, method, 1000, rng)
                    row_stab = (au_r, bp_r)
                except ValueError as exc:
                    warning_msgs.append(f"Row-tree stability skipped: {exc}")
            if col_cluster:
                try:
                    au_c, bp_c, _ = _bootstrap_stability(plot_data.values.T, metric, method, 1000, rng)
                    col_stab = (au_c, bp_c)
                except ValueError as exc:
                    warning_msgs.append(f"Column-tree stability skipped: {exc}")
            if row_stab or col_stab:
                caption += "  |  stability: 1000 multiscale bootstraps (AU red / BP green; seed 20261209)"
        parts = save_img_path.rsplit('.', 1)
        files_saved = []

        for is_amorphous in style_tasks:
            grid_lw = 0.0 if is_amorphous else 0.5
            preordered = False
            if is_amorphous:
                # Smooth AFTER reordering: the Gaussian kernel must operate on the
                # DISPLAYED (clustered) layout. Smoothing the raw file order and
                # reordering afterwards made the "smooth gradient" claim false,
                # because cells adjacent in the figure were not adjacent in the
                # smoothing window.
                ordered_vals = plot_data.values.astype(float)[np.ix_(row_order, col_order)]
                smoothed_vals = gaussian_filter(ordered_vals, sigma=smooth_sigma)
                display_data = pd.DataFrame(
                    smoothed_vals,
                    index=plot_data.index[row_order],
                    columns=plot_data.columns[col_order],
                )
                preordered = True
                note = (f"Colors: Gaussian-smoothed display (sigma={smooth_sigma}) in clustered order; "
                        f"clustering and cell annotations use the original values.")
            else:
                display_data = plot_data
                note = None

            for annot_flag in annot_settings:
                fig = self._build_figure(
                    display_data=display_data,
                    annot_data=plot_data if annot_flag else None,
                    row_order=row_order,
                    col_order=col_order,
                    row_linkage=row_linkage,
                    col_linkage=col_linkage,
                    row_cluster=row_cluster,
                    col_cluster=col_cluster,
                    grid_lw=grid_lw,
                    vmin=vmin,
                    vmax=vmax,
                    cmap=matplotlib.colormaps[settings["cmap"]],
                    fmt=fmt_str,
                    note=note,
                    caption=caption,
                    title=settings.get("title", ""),
                    preordered=preordered,
                    row_stab=row_stab,
                    col_stab=col_stab,
                )

                current_save_path = save_img_path
                file_suffix = []
                if is_amorphous:
                    file_suffix.append("smooth")
                if annot_flag:
                    file_suffix.append("annotated")
                if file_suffix:
                    current_save_path = f"{parts[0]}_{'_'.join(file_suffix)}.{parts[1]}"

                fig.savefig(current_save_path, dpi=300, bbox_inches="tight")
                files_saved.append(current_save_path)
                # Release the Agg renderer buffer and all artists deterministically;
                # CPython would GC the figure eventually, but a long session with
                # many runs should not hold megabytes of raster per figure until then.
                fig.clear()

        # Derive both output names from the stem once; string-suffix building
        # (not str.replace) so user-chosen filenames can never collide with
        # the "_normalized_data" marker.
        stem = save_img_path.rsplit('.', 1)[0]
        export_path = stem + "_normalized_data.xlsx"

        def _coph_entry(label, enabled, val):
            if not enabled:
                return (label, "off")
            if val is None:
                return (label, "cophenetic r = n/a (degenerate tree)")
            return (label, f"cophenetic r = {val:.4f}")

        quality_df = pd.DataFrame([
            ("distance metric", metric),
            ("linkage method", method),
            ("normalization", settings["norm"]),
            _coph_entry("row clustering", row_cluster, row_coph),
            _coph_entry("column clustering", col_cluster, col_coph),
        ], columns=["diagnostic", "value"])
        try:
            with pd.ExcelWriter(export_path, engine="openpyxl") as writer:
                export_df.to_excel(writer, sheet_name="Data")
                quality_df.to_excel(writer, sheet_name="Cluster Quality", index=False)
                if row_stab is not None:
                    _stability_sheet(row_stab, row_linkage, list(export_df.index)).to_excel(
                        writer, sheet_name="Stability Rows", index=False)
                if col_stab is not None:
                    _stability_sheet(col_stab, col_linkage, list(export_df.columns)).to_excel(
                        writer, sheet_name="Stability Cols", index=False)
        except ImportError:
            # pandas raises ImportError("Missing optional dependency 'openpyxl'") -
            # NOT ModuleNotFoundError - so the subclass-only except used before
            # never fired and this fallback was dead code.
            export_path = stem + "_normalized_data.csv"
            quality_path = stem + "_cluster_quality.csv"
            export_df.to_csv(export_path)
            quality_df.to_csv(quality_path, index=False)
            if row_stab is not None:
                _stability_sheet(row_stab, row_linkage, list(export_df.index)).to_csv(
                    stem + "_stability_rows.csv", index=False)
            if col_stab is not None:
                _stability_sheet(col_stab, col_linkage, list(export_df.columns)).to_csv(
                    stem + "_stability_cols.csv", index=False)
            warning_msgs.append(
                "The 'openpyxl' library is not installed. Data was saved as CSV instead of Excel, "
                f"including the cluster-quality report: {quality_path}"
            )

        self._queue.put(("status", "Done."))
        return files_saved, export_path

    # ------------------------------------------------------------------
    # Rendering: single-render Figure (no pyplot, safe from worker thread)
    # ------------------------------------------------------------------
    @staticmethod
    def _style_dendrogram(ax, color="#404040", lw=2.2):
        """Publication-style dendrogram: one solid dark color, thick lines.

        scipy's default is a 1pt rainbow-threshold coloring that looks thin
        and 'broken' on large figures; a uniform dark tree reads cleanly at
        any size and prints well in grayscale."""
        for coll in ax.collections:
            coll.set_color(color)
            coll.set_linewidth(lw)

    @staticmethod
    def _build_figure(display_data, annot_data, row_order, col_order,
                      row_linkage, col_linkage, row_cluster, col_cluster,
                      grid_lw, vmin, vmax, cmap, fmt, note=None, caption=None, title=None,
                      preordered=False, row_stab=None, col_stab=None):
        n_rows, n_cols = display_data.shape

        # Reserve an empty spacer column between the row dendrogram and the
        # heatmap. Row labels are drawn OUTSIDE the heatmap axes and can be
        # long; without a dedicated gap they extend leftwards over the
        # dendrogram lines and the tree crosses the text. Measure the actual
        # rendered width of the longest row label (real font metrics, scratch
        # canvas) and budget the canvas in INCHES: a fixed-size dendrogram
        # panel, an exactly-fitting label gutter, and the same heatmap width
        # the figure would have had before. Extremely long labels therefore
        # WIDEN the canvas instead of overflowing, so clearance is guaranteed
        # by construction for any label length.
        # Row labels render HORIZONTALLY at a fixed, readable 11 pt (user
        # requirement: always legible). The gutter therefore carries the full
        # rendered width of the longest label plus clearance.
        _mfig = Figure(figsize=(4, 1))
        FigureCanvasAgg(_mfig)
        _mrend = _mfig.canvas.get_renderer()
        label_w_px = 0.0
        for lbl in display_data.index:
            txt = _mfig.text(0, 0.5, str(lbl), fontsize=11)
            label_w_px = max(label_w_px, txt.get_window_extent(renderer=_mrend).width)
            txt.remove()
        gutter_in = label_w_px / _mrend.dpi + 0.35
        # Narrow reserved column so the normalization scale can sit DETACHED at
        # the TOP-LEFT, clear of the heatmap (reference layout).
        cbar_in = 0.6
        if row_cluster:
            drow_in = 2.2
            heat_in = max(6.4, (n_cols * 0.8 + 3) * 0.8)
            figsize = (cbar_in + drow_in + heat_in + gutter_in, max(6, n_rows * 0.5 + 2))
            ratios = [cbar_in, drow_in, heat_in, gutter_in]
        else:
            heat_in = max(8, n_cols * 0.8 + 3)
            figsize = (cbar_in + heat_in + gutter_in, max(6, n_rows * 0.5 + 2))
            ratios = [cbar_in, heat_in, gutter_in]
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        if title:
            fig.suptitle(title, fontsize=12)

        if row_cluster and col_cluster:
            gs = fig.add_gridspec(2, 4, width_ratios=ratios,
                                  height_ratios=[1.5, 4], wspace=0.02, hspace=0.02,
                                  left=0.02)
            ax_dcol = fig.add_subplot(gs[0, 2])
            ax_drow = fig.add_subplot(gs[1, 1])
            ax_heat = fig.add_subplot(gs[1, 2])
            ax_cbar = fig.add_subplot(gs[:, 0])
        elif row_cluster:
            gs = fig.add_gridspec(1, 4, width_ratios=ratios, wspace=0.02, left=0.02)
            ax_drow = fig.add_subplot(gs[0, 1])
            ax_heat = fig.add_subplot(gs[0, 2])
            ax_cbar = fig.add_subplot(gs[0, 0])
        elif col_cluster:
            gs = fig.add_gridspec(2, 3, width_ratios=ratios, height_ratios=[1.5, 4],
                                  wspace=0.02, hspace=0.02, left=0.02)
            ax_dcol = fig.add_subplot(gs[0, 1])
            ax_heat = fig.add_subplot(gs[1, 1])
            ax_cbar = fig.add_subplot(gs[:, 0])
        else:
            gs = fig.add_gridspec(1, 3, width_ratios=ratios, wspace=0.02, left=0.02)
            ax_cbar = fig.add_subplot(gs[0, 0])
            ax_heat = fig.add_subplot(gs[0, 1])

        if col_cluster:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)  # cosmetic 'identical ylims' on 2-leaf trees
                dendrogram(col_linkage, ax=ax_dcol, color_threshold=0)
            HeatmapApp._style_dendrogram(ax_dcol)
        if row_cluster:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                ddata = dendrogram(row_linkage, ax=ax_drow, orientation='left', color_threshold=0)
            HeatmapApp._style_dendrogram(ax_drow)
            if row_stab is not None:
                au_arr, bp_arr = row_stab
                node_ys = _node_ys(row_linkage, len(row_order), row_order)
                # Horizontal labels: AU above the node, BP below it (pvclust
                # convention). The row panel has ~10 vertical units per leaf
                # (scipy dendrogram coordinates), so no packing pass is needed
                # - the offset is computed analytically from the axis, with
                # the same tight-save shrink factor as the column tree.
                # Only questionable nodes (min(AU, BP) < 0.95) and the root
                # are labeled; every value is still in the export sheets.
                n_nodes = len(row_linkage)
                fig.canvas.draw()
                _tight_h_in = fig.get_tightbbox(fig.canvas.get_renderer()).height
                _fig_h_in = fig.get_size_inches()[1]
                _shrink = (_tight_h_in / _fig_h_in) if _tight_h_in > 0 else 1.0
                _px_per_unit_y = (ax_drow.get_window_extent().height * _shrink /
                                  max(np.ptp(ax_drow.get_ylim()), 1e-9))
                _text_px = 8.0 * 1.2 * fig.dpi / 72.0
                # scipy's leaf pitch is 10 units; 2x offset + text height
                # must stay under 10 -> offset <= 1.25x the text height.
                _off_y = 1.25 * _text_px / max(_px_per_unit_y, 1e-9)
                placed = []
                for k, h in enumerate(row_linkage[:, 2]):
                    if min(au_arr[k], bp_arr[k]) >= 0.95 and k != n_nodes - 1:
                        continue
                    y = node_ys[k]
                    placed.append(ax_drow.text(h, y + _off_y, f"{au_arr[k]:.2f}", color="red",
                                               fontsize=8, ha="center", va="center"))
                    placed.append(ax_drow.text(h, y - _off_y, f"{bp_arr[k]:.2f}", color="green",
                                               fontsize=8, ha="center", va="center"))
                # Sibling nodes can share both y (same display midpoint) and a
                # similar height - pack the labels apart along x toward the
                # root side (away from the heatmap).
                _declutter(placed, ax_drow, 'x', toward=-1)
            ax_drow.invert_yaxis()  # leaf 0 at top, aligned with heatmap row 0
            # For a left-oriented tree, ddata["icoord"] holds LEAF POSITIONS,
            # not distances - the tree extent lives in "dcoord". Using icoord
            # here squeezed the whole tree into ~2% of the panel (a thin
            # vertical line). Keep scipy's default root margin and add an
            # 18%-of-dmax buffer on the leaf (label) side.
            d_max = max(max(seg) for seg in ddata["dcoord"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)  # identical xlims on degenerate 2-leaf trees
                ax_drow.set_xlim(d_max * 1.05, -d_max * 0.04)
            ax_drow.axis("off")

        if preordered:
            reordered_display = display_data  # already in final clustered display order
        else:
            reordered_display = display_data.iloc[row_order, col_order]

        sns.heatmap(
            reordered_display,
            ax=ax_heat,
            cmap=cmap,
            annot=annot_data.iloc[row_order, col_order] if annot_data is not None else False,
            fmt=fmt,
            linewidths=grid_lw,
            vmin=vmin,
            vmax=vmax,
            cbar=False,
        )
        ax_heat.set_xlabel("")
        ax_heat.set_ylabel("")

        # Single layout-resolution pass: the snap below and the scale placement
        # both read resolved positions.
        fig.canvas.draw()

        # Safeguard: snap the column dendrogram to the heatmap's real extent.
        # No-op since v2.7 (seaborn's colorbar no longer shrinks ax_heat);
        # kept as cheap protection if the heatmap cell ever changes width.
        if col_cluster:
            pos_h = ax_heat.get_position()
            pos_d = ax_dcol.get_position()
            ax_dcol.set_position([pos_h.x0, pos_d.y0, pos_h.width, pos_d.height])

        # --- Normalization scale: detached bar at the TOP-LEFT ---
        # The reserved first column guarantees free space; the bar occupies the
        # UPPER part of it, beside the top of the row dendrogram and clear of
        # the heatmap - matching the reference layout. (Drawn above.)
        pos_cb = ax_cbar.get_position()
        bar_h = min(0.42, pos_cb.y1 - 0.04)
        ax_cbar.set_position([pos_cb.x0 + 0.26 * pos_cb.width,
                              pos_cb.y1 - bar_h,
                              0.46 * pos_cb.width, bar_h])
        cbar = fig.colorbar(ax_heat.collections[0], cax=ax_cbar)
        ax_cbar.tick_params(labelsize=8, length=2)
        ax_cbar.yaxis.set_ticks_position("right")
        cbar.outline.set_visible(False)

        if note:
            ax_heat.text(
                1.0, -0.14, note,
                transform=ax_heat.transAxes, ha="right", va="top",
                fontsize=7, style="italic", color="0.35"
            )
        if caption:
            fig.text(0.01, 0.005, caption, ha="left", va="bottom", fontsize=6, color="0.45")

        if col_stab is not None and col_cluster:
            au_arr, bp_arr = col_stab
            node_xs = _node_ys(col_linkage, len(col_order), col_order)
            # Horizontal labels above each node; packed in DATA units using
            # the axis geometry (px per unit from the axis window - robust),
            # never per-text extents (which proved unreliable). Only
            # questionable nodes (min(AU, BP) < 0.95) and the root are
            # labeled; every value is still in the export sheets.
            n_nodes = len(col_linkage)
            lv = 0.07 * np.ptp(ax_dcol.get_ylim())
            # Pack in display pixels against the geometry that SAVE will use.
            # bbox_inches="tight" shrinks the canvas to the artists' bbox
            # (get_tightbbox returns INCHES), and overflowing labels are
            # included by the tight save - so never grow ylim (that would
            # shrink px/unit and destabilize the packing).
            fig.canvas.draw()
            _tight_h_in = fig.get_tightbbox(fig.canvas.get_renderer()).height
            _fig_h_in = fig.get_size_inches()[1]
            _shrink = (_tight_h_in / _fig_h_in) if _tight_h_in > 0 else 1.0
            _axis_h_px = ax_dcol.get_window_extent().height
            _P = _axis_h_px * _shrink / max(np.ptp(ax_dcol.get_ylim()), 1e-9)
            pitch_d = 13.0 / max(_P, 1e-9)   # ~10 px text + 3 px gap, in data units
            size_d = 0.62 * pitch_d
            gap_d = 0.38 * pitch_d
            items = sorted(
                (h, k) for k, h in enumerate(col_linkage[:, 2])
                if min(au_arr[k], bp_arr[k]) < 0.95 or k == n_nodes - 1)
            prev_top = None
            for h, k in items:
                bottom = h + lv
                if prev_top is not None and bottom < prev_top + gap_d:
                    bottom = prev_top + gap_d
                prev_top = bottom + size_d
                y_txt = bottom + size_d / 2.0
                x = node_xs[k]
                ax_dcol.text(x - 2.4, y_txt, f"{au_arr[k]:.2f}", color="red",
                             fontsize=8, ha="center", va="center")
                ax_dcol.text(x + 2.4, y_txt, f"{bp_arr[k]:.2f}", color="green",
                             fontsize=8, ha="center", va="center")
            ax_dcol.axis("off")

        # Row labels on the RIGHT - set LAST so no later call in the render
        # path can reset the axis side back to the left. Vertical like the
        # reference layout, with a font size AUTO-FITTED to the row pitch so
        # labels never overlap ("compacted"), and never clipped by the figure
        # edge (clip_on=False + tight bbox at save).
        ax_heat.yaxis.set_ticks_position("right")
        ax_heat.yaxis.set_label_position("right")
        # Horizontal, readable labels - readability first; the gutter (sized
        # above) carries their full width.
        for t in ax_heat.get_yticklabels():
            t.set_rotation(0)
            t.set_fontsize(11)
            t.set_clip_on(False)

        return fig


if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("800x780")
    app = HeatmapApp(root)
    root.mainloop()
