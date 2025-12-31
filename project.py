# CREDIT CARD FRAUD DETECTION PROJECT
# Author: Sourabh Kumar
# Language: Python
# Algorithm: Logistic Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# 1. Load Dataset
# =========================
data = pd.read_csv("creditcard.csv")

print("Dataset Shape:", data.shape)
print(data.head())

# =========================
# 2. Check Fraud vs Normal
# =========================
print(data['Class'].value_counts())

sns.countplot(x='Class', data=data)
plt.title("Fraud vs Normal Transactions")
plt.show()

# =========================
# 3. Separate Features & Labels
# =========================
X = data.drop('Class', axis=1)
y = data['Class']

# =========================
# 4. Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# =========================
# 5. Model Training
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# 6. Prediction
# =========================
y_pred = model.predict(X_test)

# =========================
# 7. Model Evaluation
# =========================
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =========================
# 8. Test New Transaction
# =========================
sample_transaction = X.iloc[0].values.reshape(1, -1)
prediction = model.predict(sample_transaction)

if prediction[0] == 1:
    print("⚠ Fraudulent Transaction Detected")
else:
    print("✅ Normal Transaction")
