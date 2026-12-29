# HeatmapAnalyzer

Interactive desktop application for heatmap analysis of tabular scientific data.

**Citation:** Elazab, A. (2026). *HeatmapAnalyzer: Interactive heatmap analysis tool with clustering, imputation, and scientific visualization*.

## Features
- Hierarchical clustering with dendrograms
- Multiple imputation strategies (KNN, simple)
- Data normalization / scaling options
- Customizable colormaps and visualization
- Replicate handling and scientific disclosure warnings
- Headless test suite and GitHub Actions CI (Python 3.9–3.12)

## Citation

If you use HeatmapAnalyzer in academic work, please cite:

> Elazab, A. (2026). HeatmapAnalyzer: An interactive desktop tool for heatmap analysis, hierarchical clustering, imputation, and scientific visualization of tabular data. [Software]. https://github.com/elazabemah-commits/HeatmapAnalyzer

## Files
- `Heatmap.py` — main application (replace with full source from the release zip if needed)
- `test_heatmap.py` — headless test suite
- `requirements.txt` — pinned dependencies
- `RUN_TESTS.bat` — Windows test runner
- `.github/workflows/tests.yml` — CI on Python 3.9–3.12
- `User_Manual.pdf` — user documentation (add from the original package)

## Requirements
See `requirements.txt`. Install with:
```bash
pip install -r requirements.txt
```
Run the app:
```bash
python Heatmap.py
```
Run tests:
```bash
python test_heatmap.py
```
or on Windows: `RUN_TESTS.bat`.

## License
All rights reserved unless otherwise noted by the author.
