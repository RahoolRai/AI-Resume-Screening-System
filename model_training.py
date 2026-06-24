import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("=" * 50)
print("DAY 3 - MACHINE LEARNING MODEL DEVELOPMENT")
print("=" * 50)

# Load Dataset
df = pd.read_csv("cleaned_resume.csv")

print("\nDataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# Features and Target
X = df["resume_text"]
y = df["shortlisted"]

# Convert text into machine-readable format
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(X)

print("\nTF-IDF Vectorization Completed")
print("Feature Matrix Shape:", X.shape)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTrain-Test Split Completed")

# ==========================
# Logistic Regression
# ==========================

print("\nTraining Logistic Regression...")

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

# ==========================
# Random Forest
# ==========================

print("Training Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

# ==========================
# Evaluation Function
# ==========================

def evaluate_model(model_name, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted"
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted"
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted"
    )

    print("\n" + "=" * 40)
    print(model_name)
    print("=" * 40)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nConfusion Matrix")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report")
    print(classification_report(y_true, y_pred))

    return accuracy

# Evaluate Models

lr_accuracy = evaluate_model(
    "Logistic Regression",
    y_test,
    lr_pred
)

rf_accuracy = evaluate_model(
    "Random Forest",
    y_test,
    rf_pred
)

# ==========================
# Comparison Report
# ==========================

print("\n" + "=" * 50)
print("MODEL COMPARISON REPORT")
print("=" * 50)

print(f"Logistic Regression Accuracy : {lr_accuracy:.4f}")
print(f"Random Forest Accuracy       : {rf_accuracy:.4f}")

# Best Model Selection

if rf_accuracy > lr_accuracy:
    best_model = rf
    best_model_name = "Random Forest"
else:
    best_model = lr
    best_model_name = "Logistic Regression"

print(f"\nBest Model Selected: {best_model_name}")

# ==========================
# Save Model Files
# ==========================

joblib.dump(
    best_model,
    "model/resume_model.pkl"
)

joblib.dump(
    tfidf,
    "model/tfidf.pkl"
)

print("\nModel Files Saved Successfully!")

print("model/resume_model.pkl")
print("model/tfidf.pkl")

# ==========================
# Accuracy Report File
# ==========================

with open("accuracy_report.txt", "w") as f:

    f.write("DAY 3 MODEL COMPARISON REPORT\n\n")

    f.write(
        f"Logistic Regression Accuracy : {lr_accuracy:.4f}\n"
    )

    f.write(
        f"Random Forest Accuracy : {rf_accuracy:.4f}\n"
    )

    f.write(
        f"\nBest Model : {best_model_name}"
    )

print("\naccuracy_report.txt Generated")

print("\nDAY 3 COMPLETED SUCCESSFULLY")