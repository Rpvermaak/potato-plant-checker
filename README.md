# Potato Plant Checker

Classifies a phone photo of a potato plant as healthy, early blight, late blight, pest or unsure.
ML Zoomcamp 2026 capstone 1.

## Data

**Shortcut (recommended for reviewers):** the prepared images and manifest
(87 MB) are at [processed.zip](https://drive.google.com/file/d/1KSpUye31oShGUBDD8P7Bn4KpYoON6p-g/view?usp=sharing).
Unzip it in the repo root with `unzip processed.zip`. This skips both
downloads (about 8 GB) and `prepare_data.py`.

**Full route:** the data is not in this repo. You need two public datasets,
both licensed CC BY 4.0.


**1. Tanzania potato photos** (early blight, late blight, healthy). About 7.2 GB, from Zenodo record 8286529:

    uv run python download_data.py

This downloads three zips into `data/raw/tanzania/` and unzips them. It is slow (Zenodo can be
under 1 MB/s), so keep your computer awake. On a Mac: `caffeinate -i uv run python download_data.py`.
If it is interrupted, run it again: finished zips are skipped.

**2. Indonesian potato photos** (Pest, Phytopthora, Healthy). About 0.8 GB, manual download:

1. Open https://data.mendeley.com/datasets/ptz377bwb8/1 and click **Download All**.
2. Unzip it.
3. Move the folder so the class folders are directly inside `data/raw/indonesia/`
   (for example `data/raw/indonesia/Pest/`).

Expected layout:

    data/raw/
    ├── tanzania/   earlyblt/, lateblt/, healthy/
    └── indonesia/  Bacteria/, Fungi/, Healthy/, Nematode/, Pest/, Phytopthora/, Virus/

### Citations

- Tanzania: Laizer, H., Mduma, N., Machuve, D., Lyimo, T., Babirye, C., Swai, J., & Siwingwa, A. (2023). *Irish Potato Imagery Dataset for Early Detection of Crop Diseases* (Version 01) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8286529
- Indonesia: Shabrina, N. H., Indarti, S., Maharani, R., Kristiyanti, D. A., Irmawati, Prastomo, N., & M, T. A. (2023). *Potato Leaf Disease Dataset in Uncontrolled Environment* (V1) [Data set]. Mendeley Data. https://doi.org/10.17632/ptz377bwb8.1