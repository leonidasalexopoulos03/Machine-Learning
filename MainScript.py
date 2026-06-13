
# MainScript.py
# Αλεξόπουλος Λεωνίδας – ΑΜ: 21390006
# -*- coding: utf-8 -*- 


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, accuracy_score, classification_report
)

DATA_FILE = "Dataset2Use_Assignment.xlsx"
OUTPUT_DIR = "OutputData"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "classification_results.xlsx")
RANDOM_STATE = 42
TEST_SIZE = 0.25

print("Φόρτωση δεδομένων από το αρχείο που μας δόθηκε :", DATA_FILE)
df = pd.read_excel(DATA_FILE, decimal=",")
print(df.head())

if "ΕΝΔΕΙΞΗ ΑΣΥΝΕΠΕΙΑΣ (=2) (ν+1)" in df.columns:
    status_col = "ΕΝΔΕΙΞΗ ΑΣΥΝΕΠΕΙΑΣ (=2) (ν+1)"
else:
    raise ValueError('Η στήλη "ΕΝΔΕΙΞΗ ΑΣΥΝΕΠΕΙΑΣ (=2) (ν+1)" δεν βρέθηκε.')

X = df.iloc[:, 0:11].copy()
y_raw = df[status_col].copy()
print(f"Χρησιμοποιείται στήλη target: {status_col}")

y = y_raw.map({1: 0, 2: 1})
if y.isnull().any():
    raise ValueError(f"Βρέθηκαν μη αναμενόμενες τιμές στη στήλη '{status_col}'. Επιτρέπονται μόνο 1 ή 2.")

print(f"Feature matrix: {X.shape}, Target vector: {y.shape}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
print("Train:", X_train.shape)
print("Test :", X_test.shape)

counts = y_train.value_counts()
print("Προκαταγραφές (train):", counts.to_dict())
major_class = counts.idxmax()
minor_class = counts.idxmin()
major_count = counts.max()
minor_count = counts.min()
if major_count > 3 * minor_count:
    target_major = 3 * minor_count
    np.random.seed(RANDOM_STATE)
    major_idx = y_train[y_train == major_class].index
    minor_idx = y_train[y_train == minor_class].index
    downsampled_major_idx = np.random.choice(major_idx, size=target_major, replace=False)
    keep_idx = np.concatenate([minor_idx, downsampled_major_idx])
    X_train = X_train.loc[keep_idx].sample(frac=1, random_state=RANDOM_STATE)
    y_train = y_train.loc[keep_idx].reindex(X_train.index)
    print("Downsampling applied. Νέα κατανομή:", y_train.value_counts().to_dict())
else:
    print("Downsampling όχι απαραίτητο")


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = [
    ("LDA", LinearDiscriminantAnalysis()),
    ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ("KNN_k=5", KNeighborsClassifier(n_neighbors=5)),
    ("KNN_k=7", KNeighborsClassifier(n_neighbors=7)),
    ("KNN_k=9", KNeighborsClassifier(n_neighbors=9)),
    ("GaussianNB", GaussianNB()),
    ("SVM_rbf", SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE)),
    ("MLP_64-32", MLPClassifier(hidden_layer_sizes=(64,32), max_iter=400, random_state=RANDOM_STATE)),
]

results = []
constraint_results = []
for name, clf in models:
    print(f"\n Εκπαίδευση: {name} ")
    clf.fit(X_train_scaled, y_train)

    
    y_train_pred = clf.predict(X_train_scaled)
    y_test_pred = clf.predict(X_test_scaled)

   
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred, labels=[0,1]).ravel()
    precision = precision_score(y_test, y_test_pred, zero_division=0)
    recall = recall_score(y_test, y_test_pred, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    acc = accuracy_score(y_test, y_test_pred)
    # Specificity για Healthy κλάση = 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}, Specificity: {specificity:.4f}")
    print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    # Καταγραφή γραμμών train/test για το Excel 
    row_train = {
        "Classifier Name": name,
        "Train/Test Set": "train",
        "Samples Count": X_train.shape[0],
        "TP": int((confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel()[3]) if len(confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel())==4 else 0),
        "TN": int((confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel()[0]) if len(confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel())==4 else 0),
        "FP": int((confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel()[1]) if len(confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel())==4 else 0),
        "FN": int((confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel()[2]) if len(confusion_matrix(y_train, y_train_pred, labels=[0,1]).ravel())==4 else 0),
        "Precision": round(precision_score(y_train, y_train_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_train, y_train_pred, zero_division=0), 4),
        "F1 Score": round(f1_score(y_train, y_train_pred, zero_division=0), 4),
        "Accuracy": round(accuracy_score(y_train, y_train_pred), 4),
    }
    row_test = {
        "Classifier Name": name,
        "Train/Test Set": "test",
        "Samples Count": X_test.shape[0],
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "Accuracy": round(acc, 4),
    }

    constraint_results.append({
        'name': name,
        'recall': recall,
        'specificity': specificity,
        'precision': precision,
        'f1': f1,
        'accuracy': acc
    })

    results.append(row_train)
    results.append(row_test)

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

results_df = pd.DataFrame(results)
cols_order = ["Classifier Name", "Train/Test Set", "Samples Count", "TP", "TN", "FP", "FN", "Precision", "Recall", "F1 Score", "Accuracy"]
results_df = results_df[cols_order]
results_df.to_excel(OUTPUT_FILE, index=False)
print("Αρχείο:", OUTPUT_FILE)

print("\nΈλεγχος περιορισμών απόδοσης: Recall (Bankrupt) >= 0.62, Specificity (Healthy) >= 0.70")
passed = []
for r in constraint_results:
    status = "PASS" if (r['recall'] >= 0.62 and r['specificity'] >= 0.70) else "FAIL"
    print(f"{r['name']}: Recall={r['recall']:.3f}, Specificity={r['specificity']:.3f} -> {status}")
    if status == "PASS":
        passed.append(r['name'])

if len(passed) > 0:
    print("\nΜοντέλα που ικανοποιούν ΚΑΙ τους δύο περιορισμούς:", ", ".join(passed))
else:
    print("\nΚανένα μοντέλο δεν ικανοποιεί και τους δύο περιορισμούς.")


print("Ολοκληρώθηκε επιτυχώς")
