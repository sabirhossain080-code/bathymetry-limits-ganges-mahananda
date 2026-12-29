# Can satellite surface observations improve on constant-depth bathymetry in turbid sand-bed rivers?

Reproducibility code, model-tuning records, and aggregated numerical outputs accompanying the manuscript submitted to *Remote Sensing Applications: Society and Environment* (Elsevier):

> Hossain, M. S., Hossain, M. S., & [Third Author Name] (2026). *Can satellite surface observations improve on constant-depth bathymetry in turbid sand-bed rivers? Evidence from the Ganges–Padma and Mahananda, Bangladesh.*

## Repository Contents

- `scripts/`: Analysis, nested hyperparameter tuning, graph neural network training, spatial block cross-validation, bootstrap/*t*-interval inference, alternative water-level target checks, and legacy figure scripts.
- `data_derived/6_Supplementary_Data_RSASE_v9.4.xlsx`: All manuscript and supplementary tables (**Tables 1–6** and **Tables S1–S25**, including per-block geometry and fold-specific `N0-Median` comparisons).
- `data_derived/tuning/`: Saved tuning grids, selected graph-network settings, validation scheme tables, and alternative target diagnostics.
- `data_derived/summary_tables/`: Aggregated JSON result summaries and discharge-sensitivity time series (no individual surveyed cross-section depths or bed elevations).
- `figures/`: Final 300-dpi LZW-compressed manuscript figures (`Figure_1.tif`–`Figure_5.tif`).

## Data Sharing & Access Restrictions

- **Publicly available satellite & network inputs**:
  - SWOT Version D river products: NASA PO.DAAC
  - SWORD v17b river network database: Zenodo (`https://doi.org/10.5281/zenodo.3898569`)
  - Sentinel-1 RTC, Sentinel-2, and Copernicus GLO-30: Microsoft Planetary Computer
- **Excluded restricted records**: Raw cross-section bathymetric surveys and hydrometric gauge records from the Bangladesh Water Development Board (BWDB) and Center for Environmental and Geographic Information Services (CEGIS) are **strictly excluded** from this repository in accordance with agency data-sharing agreements. Researchers may request them directly from BWDB/CEGIS.

## Note on Local File Paths

Some scripts in `scripts/` retain original local directory constants (e.g., `/home/...`) from the authors' compute environment. Point those input path variables to your local copies of the public satellite products and authorized BWDB/CEGIS survey files before rerunning the full pipeline.

## Software Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

## License

Code is released under the **MIT License** (`LICENSE`). Derived aggregated tables and figures are shared under **CC BY 4.0**.
