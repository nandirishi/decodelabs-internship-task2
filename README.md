# Task 2 - Supervised Learning Classification

This folder contains `project2_classification.py`, a supervised learning example that trains and evaluates a K-Nearest Neighbors classifier on the Iris dataset.

## Overview

- Loads the Iris dataset from scikit-learn.
- Splits data into 80% training and 20% validation.
- Standardizes features with `StandardScaler`.
- Trains `KNeighborsClassifier` with `n_neighbors=5`.
- Evaluates model performance using a confusion matrix, classification report, and macro F1 score.

## Usage

1. Open a terminal in `task2`.
2. Run:
   ```bash
   python project2_classification.py
   ```
3. View the printed confusion matrix and classification metrics.

## Requirements

- Python
- `numpy`
- `scikit-learn`

## Author

- Rishika Nandi (CSE AI & ML, KIIT University)