# GINGER

> **Status (2026):** This repository is the public baseline of GINGER and remains fully usable as documented below. Development has continued substantially beyond this version; see *Where GINGER is now* near the end of this README.

GINGER: A reproducible deep learning pipeline in Python and R for taxonomic analysis. This tool trains a model on your image data, extracts features, and runs a full suite of statistical analyses (PCA, UMAP, SHAP) to aid in species discovery and validation.
# GINGER: The Genomic and Image Networked Grouping Explorer

**Version:** 3.1 (Dual Python/R Pipelines)
**Computational Pipeline Developed By:** Anima Audire Labs, LLC, with assistance from Gemini

---

## 1. Abstract

The **GINGER** pipeline is a robust and reproducible bioinformatics tool designed for the taxonomic analysis of species with high phenotypic plasticity. It provides a state-of-the-art, end-to-end deep learning workflow that integrates image processing, model training, feature extraction, and a comprehensive suite of statistical analyses. This project provides parallel pipelines in both **Python** and **R** that are controlled by the same simple configuration file, making these advanced techniques accessible to researchers from diverse computational backgrounds.

---

## 2. The GINGER Pipeline Workflow

The pipeline is architected as a single script (either `GINGER_pipeline.py` or `GINGER_pipeline.R`) controlled by a **master configuration file (`config.yaml`)**. The user can choose to run any or all of the three internal stages:

1.  **Model Training:** Trains a deep learning model to recognize the visual differences between species using transfer learning.
2.  **Deep Feature Extraction:** Uses the trained model to convert every image into a rich numerical "fingerprint."
3.  **Visualization & Analysis:** Analyzes the "digital fingerprints" to find patterns, create plots (PCA, UMAP, etc.), and run statistical tests.

**Your images** go in one folder per species (or other group). The folder name is used as the label:

```text
image_data_folder/
    species_A/   image1.jpg, image2.jpg, ...
    species_B/   ...
```

---

## 3. Installation and Setup

Choose the setup instructions for your preferred language.

### Option 1: Python Pipeline Setup

**Prerequisites:**
* **Python 3.10+ (64-bit)**

**Setup Steps:**

1.  **Get the code and move into its folder:**
    ```bash
    git clone https://github.com/RobotWhiteBread/GINGER.git
    cd GINGER
    ```
2.  **Create & Activate a Virtual Environment:**
    * Windows (PowerShell):
        ```powershell
        python -m venv .venv
        .\.venv\Scripts\Activate.ps1
        ```
    * macOS / Linux:
        ```bash
        python3 -m venv .venv
        source .venv/bin/activate
        ```
3.  **Install the Python Packages from `requirements.txt`:**
    ```bash
    pip install -r requirements.txt
    ```
    This installs the 16 packages the pipeline imports and their dependencies. To train on an NVIDIA GPU, first install the `torch` and `torchvision` build for your CUDA version with the command from [pytorch.org](https://pytorch.org/get-started/locally/), then run the line above. Without a GPU the pipeline runs on the CPU.

4.  **(Optional) Check the installation.** This draws a small set of synthetic leaf images and runs all three stages on them. It needs no data of your own, no GPU and no internet, and takes about a minute:
    ```bash
    pip install pytest
    python -m pytest tests
    ```

### Option 2: R Pipeline Setup

**Prerequisites:**
* **R** (4.1 or newer) and, optionally, **RStudio Desktop**
* **Python 3** on your PATH (the `argparse` R package uses it to read the command-line flags)

**Setup Steps:**

1.  **Install Core R Packages**: Open R or RStudio and run the following command in the Console.
    ```R
    install.packages(c("torch", "torchvision", "magick", "rsample", "magrittr", "yaml", "logger", "argparse", "dplyr", "readr", "tidyr", "ggplot2", "MASS", "umap", "Rtsne", "dbscan", "mclust", "cluster", "randomForest", "plotly", "htmlwidgets"))
    ```
2.  **Install Torch Backend**: After the packages are installed, run this second command in the Console.
    ```R
    torch::install_torch()
    ```

The first four packages and the Torch backend are only needed for training and feature extraction. The analysis stage (`--visualize`) runs without them, so it can also analyse a features file produced by the Python pipeline.

> **Status of the R pipeline.** The analysis stage has been run end to end and gives the same clustering scores as the Python pipeline on the same features. The training and feature-extraction stages were rewritten against the current `torch` and `torchvision` R packages but have not yet been run end to end. If you hit a problem there, please open an issue, or run those two stages with the Python pipeline.

---

## 4. How to Run the Pipeline

1.  **Create Your Configuration:**
    * Copy `config.example.yaml` and rename it to `config.yaml`.
    * Open and edit your new `config.yaml`. **Crucially, update the `image_data_root` and `output_dir` paths.**
    * `exclude_dirs` and `exclude_files` are optional. Delete the example entries if you have nothing to exclude.

2.  **Run from the Terminal:**
    * **To run the Python pipeline:**
        ```bash
        python GINGER_pipeline.py --train --extract --visualize
        ```
    * **To run the R pipeline:**
        ```bash
        Rscript GINGER_pipeline.R --train --extract --visualize
        ```
      The R analysis stage reports Random Forest feature importance and out-of-bag accuracy in place of SHAP, uses the Local Outlier Factor alone for outliers, and saves `_feature_importance.png` instead of `_shap_summary.png`. Its trained model is saved as `_best_model.pt`.
    Each flag switches on one stage, so a later stage can be re-run without repeating the earlier ones. For example, `--visualize` alone re-analyses the features saved by a previous `--extract`. Use `--config path/to/file.yaml` to point at a configuration file other than `config.yaml`.

3.  **Find Your Results** in `output_dir`. The Python pipeline writes (each file name starts with your `project_name`):

    | File | What it is |
    | --- | --- |
    | `_best_model.pth` | Weights of the model with the best validation accuracy |
    | `processed_deep_features.csv` | One row per image: its deep features, file path and class |
    | `_PCA_2D.png`, `_LDA_2D.png`, `_UMAP_2D.png` | 2D maps of the images, coloured by class |
    | `_pca_3D_interactive.html` | Rotatable 3D PCA plot with a convex hull per class |
    | `_tsne_with_outliers.png` | t-SNE map with flagged outliers marked |
    | `_manova_results.txt` | MANOVA on the first three principal components |
    | `_kmeans_confusion_matrix.png` | KMeans clusters against the true labels |
    | `_shap_summary.png` | The deep features that matter most for telling the classes apart |
    | `_suspect_samples_for_review.csv` | Per-image cluster, outlier, neighbour-consistency and hybrid-candidate flags for manual review |

    The log also reports the validation accuracy per epoch, clustering scores, and a cross-validated Random Forest accuracy on the features.

---
## 5. Broader Applications in a University Setting

While designed for *Hexastylis*, the GINGER pipeline is a versatile tool with numerous innovative applications across scientific and university domains.

* **Taxonomy & Systematics**
    * **Scientific Use:** Rapidly screen thousands of specimens from digitized herbarium collections to flag potential new species, identify mislabeled sheets based on outlier detection, or delineate cryptic species complexes that are morphologically similar but genetically distinct.
    * **Non-Technical Analogy:** Think of it as a super-powered museum assistant. It can scan an entire collection of pressed plants and instantly flag any that look out of place or might be a new species no one has noticed before.

* **Ecology & Phenotyping**
    * **Scientific Use:** Quantify morphological variation across environmental gradients. For example, analyze leaf shape changes in a plant species at different elevations, moisture levels, or soil types to study phenotypic plasticity.
    * **Non-Technical Analogy:** It can measure how a plant's appearance changes based on where it lives. For example, it can show if the same type of tree grows leaves that are rounder at the bottom of a mountain and pointier at the top.

* **Agriculture & Crop Science**
    * **Scientific Use:** Analyze images of crops to detect early signs of nutrient deficiency or disease based on subtle color and texture changes. It can also be used to phenotype different cultivars by quantifying differences in fruit size, shape, or plant architecture.
    * **Non-Technical Analogy:** It's like a "robot farmer" that can look at pictures of a field of corn and spot sick plants weeks before a human could. It can also help breeders by precisely measuring which new crop varieties grow the biggest and best fruit.

* **Cell Biology & Medicine**
    * **Scientific Use:** Classify cell types, disease states (e.g., cancerous vs. healthy), or the effects of a drug treatment from microscope slide images. The feature extraction can turn complex cell images into quantitative data for statistical analysis.
    * **Non-Technical Analogy:** It can be trained to be a digital pathologist. It looks at cells under a microscope and learns to tell the difference between healthy ones and cancerous ones, helping doctors make faster diagnoses.

* **Educational Tool**
    * **Scientific Use:** Serve as a complete, real-world example for teaching students in bioinformatics, data science, or machine learning courses how to build and use an end-to-end AI research pipeline, from data ingestion to final publication-ready figures.
    * **Non-Technical Analogy:** It's a perfect "science fair project on steroids." It provides a ready-made example that lets students learn how real-world AI research is done, using the same tools that professional scientists use.

---
## 6. Where GINGER is now

The version in this repository is the public baseline: a reproducible deep-learning pipeline for taxonomic analysis, with parallel Python and R implementations driven by a shared config.

Since this release, GINGER has grown into a full discovery-and-validation platform in private development:

- Multi-method feature extraction and statistical review well beyond the baseline suite
- Benchmark harnesses against public botanical datasets
- A defensibility layer built so a taxonomic claim has to earn its way out of the pipeline: claims ledger, blind-lock validation, negative controls, power analysis, and release gates
- Applied casework underway with university collaborators

The generalized, domain-neutral version of that defensibility layer is published separately as [research-defensibility-kit](https://github.com/RobotWhiteBread/research-defensibility-kit).

Results from the current platform are held for peer review, so the current engine is not published here yet. Code and findings will land publicly as they clear validation and publication. For the broader research program, see [my profile](https://github.com/RobotWhiteBread).

## 7. Citing the GINGER Pipeline

If you use this software in your research, please use the "Cite this repository" button on the GitHub sidebar.
