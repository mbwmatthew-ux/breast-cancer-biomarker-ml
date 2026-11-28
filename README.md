# Breast Cancer Tumor Biomarker Analysis & Diagnostic Classifier

Exploratory data analysis, statistical hypothesis testing, and machine learning classification on the Wisconsin Breast Cancer Diagnostic dataset ($n = 569$ patient biopsies).

## Key Findings
* **Feature Engineering (`radius_growth`):** Engineered a custom morphological variability metric (`worst radius - mean radius`) capturing nuclear size heterogeneity within a biopsy.
* **Statistical Validation:** Two-sample independent t-test confirmed a highly significant separation between malignant and benign tumors ($t = 24.11$, $p = 6.44 \times 10^{-89}$).
* **Diagnostic Modeling:** A Random Forest classifier achieved **95.61% accuracy** on unseen test patients ($n = 114$), with `radius_growth` ranking as the **#4 most important predictor** (10.57% feature importance) out of 31 features.

![Tumor Radius Growth Boxplot](radius_growth_boxplot.png)

## Tools Used
* **Data Wrangling & Stats:** Python, `pandas`, `scipy.stats`
* **Visualization:** `seaborn`, `matplotlib`
* **Machine Learning:** `scikit-learn` (Random Forest)
