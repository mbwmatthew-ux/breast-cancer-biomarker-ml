import pandas as pd
from sklearn.datasets import load_breast_cancer

raw = load_breast_cancer()
df = pd.DataFrame(raw.data, columns=raw.feature_names)
df["diagnosis"] = raw.target  # 0 = Malignant (cancerous), 1 = Benign (non-cancerous)

df["radius_growth"] = df["worst radius"] - df["mean radius"]

malignant_growth = df[df["diagnosis"] == 0]["radius_growth"]
benign_growth = df[df["diagnosis"] == 1]["radius_growth"]

from scipy.stats import ttest_ind


t_stat, p_val = ttest_ind(malignant_growth, benign_growth)

print(f"T-statistic: {t_stat:.2f}")
print(f"P-value: {p_val:.2e}")

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
sns.boxplot(x="diagnosis", y="radius_growth", data=df)
plt.title(f"Tumor Radius Growth by Diagnosis ( p = {p_val:.2e})")
plt.xticks([0,1], ["Malignant (0)", "Benign (1)"])
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
x = df.drop("diagnosis", axis=1)
y=df["diagnosis"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(x_train, y_train)
predictions = model.predict(x_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Diagnostic Accuracy on Unseen Tumors: {accuracy:.2%}")

importance = pd.Series(model.feature_importances_, index=x.columns)
print(importance.sort_values(ascending=False).head(5))

