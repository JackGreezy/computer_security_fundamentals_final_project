# Network Intrusion Detection with Machine Learning

**ECE379K Final Project**  
Jack Greenberg - UT Austin, Fall 2025

## Project Overview

Comparative evaluation of machine learning classifiers for network intrusion detection using the UNSW-NB15 dataset. The project examines model performance under distribution shift vs. i.i.d. conditions.

**Models evaluated:** Logistic Regression, Linear SVM, Random Forest, Gradient Boosting

## Repository Structure

```
.
├── final_project_pipeline.py   # Main experiment code
├── final-report-template.tex   # LaTeX report source
├── final-report-template.pdf   # Compiled report
├── data/                       # UNSW-NB15 dataset
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
└── artifacts/                  # Generated outputs
    ├── metrics.csv
    ├── roc_*.png
    ├── pr_*.png
    └── confusion_*.png
```

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib

Install: `pip install pandas numpy scikit-learn matplotlib`

## Usage

```bash
python final_project_pipeline.py
```

Results are saved to `artifacts/`.

## Dataset

UNSW-NB15 network intrusion dataset (Moustafa & Slay, 2015). Binary classification task: Normal traffic vs. Fuzzers attacks.
