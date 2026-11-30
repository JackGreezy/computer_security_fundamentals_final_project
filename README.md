# Network Intrusion Detection Under Distribution Shift

**UT Austin · ECE 379K, Computer Security Fundamentals · Final project · Fall 2025**

This project compares four supervised classifiers on a binary network-flow task using UNSW-NB15. It asks how well a model identifies the dataset's **Fuzzers** class when evaluated on a different traffic distribution, and how that compares with a random train/test split.

## What I built

[The Python pipeline](final_project_pipeline.py) filters the published data to normal and Fuzzers traffic, selects numerical flow features, and trains logistic regression, linear SVM, random forest, and gradient boosting models. It evaluates them on two splits:

- **Provided split.** The benchmark's training and test files, filtered separately. The Fuzzers share rises from about 14% in training to about 25% in testing.
- **Random split.** A stratified 70/30 split after combining the two filtered files.

The pipeline records accuracy, precision, recall, F1, and ROC-AUC. It also saves precision-recall curves, ROC curves, and confusion matrices.

## Results

| Model | F1, provided split | F1, random split |
| --- | ---: | ---: |
| Logistic regression | 0.589 | 0.672 |
| Linear SVM | **0.646** | 0.673 |
| Random forest | 0.287 | **0.763** |
| Gradient boosting | 0.230 | 0.689 |

Random forest had the highest F1 in the random split. Linear SVM had the highest F1 on the provided split. Random forest identified only about 17% of Fuzzers flows in the provided test set at the evaluated decision threshold, illustrating how much the choice of test split mattered for this experiment.

[Final report](final-report-template.pdf) · [Full metrics](artifacts/metrics.csv) · [Dataset counts and features](artifacts/dataset_stats.json) · [UNSW-NB15 dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

## Reproduce the experiment

From the repository root, with Python 3.8 or newer:

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scikit-learn matplotlib
python final_project_pipeline.py
~~~

The pipeline reads the bundled CSVs under `data/` and writes its outputs to `artifacts/`. Use a fresh checkout to regenerate the results without overwriting a working copy's outputs.
