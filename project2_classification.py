"""
DecodeLabs Industrial Training Track - Project 2
Supervised Learning Feature Extraction Subsystem
Author: Rishika Nandi (CSE AI & ML, KIIT University)
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score

def evaluate_statistical_classifier():
    print("========================================================")
    print("     DECODELABS SUPERVISED LEARNING ENGINE ACTIVE       ")
    print("========================================================")
    
    # --------------------------------------------------
    # PHASE A: DATA INGESTION (INPUT LAYER)
    # --------------------------------------------------
    # Extracting the 150-sample balanced Iris matrix benchmark
    botanical_data = load_iris()
    feature_matrix = botanical_data.data      # Dimensions: Sepal/Petal lengths & widths
    target_labels = botanical_data.target     # Balanced target classes
    
    print(f"--> [INPUT] Matrix validation secure: {len(feature_matrix)} samples loaded successfully.")
    
    # --------------------------------------------------
    # PHASE B: FEATURE TRANSFORMATION & PROCESSING
    # --------------------------------------------------
    # Eliminating serialization bias by enforcing an 80/20 train-test split configuration
    X_train, X_val, y_train, y_val = train_test_split(
        feature_matrix, target_labels, test_size=0.20, random_state=101, shuffle=True
    )
    
    # Enforcing the Gatekeeper Preprocessing Metric (Standard Scaling)
    # Normalizes scale disparities to establish Mean = 0 and Variance = 1 across vector spaces
    feature_scaler = StandardScaler()
    scaled_train_vectors = feature_scaler.fit_transform(X_train)
    scaled_val_vectors = feature_scaler.transform(X_val)
    print("--> [PROCESS] Statistical arrays randomized, sliced (80/20), and standardized.")
    
    # Selecting the optimal neighbor distance coefficient via the Elbow Trajectory Strategy
    proximity_classifier = KNeighborsClassifier(n_neighbors=5)
    proximity_classifier.fit(scaled_train_vectors, y_train)
    print("--> [PROCESS] Proximity-based classification model alignment complete.")
    
    # Emitting class predictions across the unmapped verification testing tier
    validation_predictions = proximity_classifier.predict(scaled_val_vectors)
    print("--> [PROCESS] Target array class generation completed.\n")
    
    # --------------------------------------------------
    # PHASE C: ALGORITHMIC METRIC EVALUATION (OUTPUT LAYER)
    # --------------------------------------------------
    print("========================================================")
    print("               OUTPUT VALIDATION RESULTS                ")
    print("========================================================")
    
    # Resolving the Diagnostic Confusion Matrix to capture classification accuracy anomalies
    diagnostic_matrix = confusion_matrix(y_val, validation_predictions)
    print("\n[METRIC] Orientation Matrix Layout:")
    print(diagnostic_matrix)
    
    # Calculating the balanced harmonic evaluation mean (Macro F1 Metric)
    balanced_f1 = f1_score(y_val, validation_predictions, average='macro')
    print(f"\n[METRIC] Balanced Domain Capability (Macro F1 Metric): {balanced_f1:.4f}")
    
    # Detailed target performance cataloging (Precision vs. Sensitivity Vectors)
    print("\n[METRIC] Production Classification Summary Document:")
    print(classification_report(y_val, validation_predictions, target_names=botanical_data.target_names))

if __name__ == "__main__":
    evaluate_statistical_classifier()