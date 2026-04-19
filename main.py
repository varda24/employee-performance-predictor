import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# STEP 1: CREATE SYNTHETIC DATA
# -----------------------------
np.random.seed(42)
data_size = 500

data = pd.DataFrame({
    "Age": np.random.randint(22, 60, data_size),
    "Experience": np.random.randint(1, 20, data_size),
    "Department": np.random.choice(["HR", "Sales", "IT", "Finance"], data_size),
    "Salary": np.random.randint(20000, 150000, data_size),
    "TrainingHours": np.random.randint(5, 100, data_size),
    "WorkHours": np.random.randint(30, 60, data_size)
})

# -----------------------------
# STEP 2: PERFORMANCE LOGIC (3 CLASSES)
# -----------------------------
data["Performance"] = (
    data["Experience"] * 3 +
    data["TrainingHours"] * 1 +
    data["WorkHours"] * 0.5
)

data["Performance"] = pd.cut(
    data["Performance"],
    bins=[0, 80, 150, 300],
    labels=["Low", "Medium", "High"]
)

print("\nDataset Preview:\n", data.head())

# -----------------------------
# STEP 3: ENCODING
# -----------------------------
le_dept = LabelEncoder()
le_perf = LabelEncoder()

data["Department"] = le_dept.fit_transform(data["Department"])
data["Performance"] = le_perf.fit_transform(data["Performance"])

# -----------------------------
# STEP 4: SPLIT DATA
# -----------------------------
X = data.drop("Performance", axis=1)
y = data["Performance"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 5: MODEL TRAINING
# -----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# STEP 6: EVALUATION
# -----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# STEP 7: SAVE MODEL
# -----------------------------
joblib.dump(model, "models/performance_model.pkl")
print("\nModel saved successfully!")

# -----------------------------
# STEP 8: SAVE GRAPHS
# -----------------------------
sns.countplot(x=y)
plt.title("Performance Distribution")
plt.savefig("images/performance_distribution.png")
plt.clf()

importances = model.feature_importances_
features = X.columns

plt.barh(features, importances)
plt.title("Feature Importance")
plt.savefig("images/feature_importance.png")
plt.clf()

data.to_csv("outputs/generated_dataset.csv", index=False)