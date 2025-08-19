import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from lightgbm import LGBMClassifier

# Load data
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Drop id
X = train.drop(["id", "y"], axis=1)
y = train["y"]
X_test = test.drop("id", axis=1)

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)

# Align columns
X, X_test = X.align(X_test, join="left", axis=1, fill_value=0)

# Train/val split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# LightGBM model
model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    random_state=42
)
model.fit(X_train, y_train)

# Validation
y_pred = model.predict(X_val)
y_proba = model.predict_proba(X_val)[:, 1]

print(classification_report(y_val, y_pred))
print("ROC-AUC:", roc_auc_score(y_val, y_proba))

# Predictions on test set
test["y_pred"] = model.predict(X_test)
test[["id", "y_pred"]].to_csv("submission.csv", index=False)
print("✅ Predictions saved to submission.csv")
