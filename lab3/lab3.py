"""
Decision Tree Lab - Starter Code
=================================
Dataset: "Should I play tennis today?" (a classic tiny teaching dataset)
Each row is a PAST DAY with known weather conditions and whether tennis
was played. This is our LABELED training data -> supervised learning.

Fill in the TODOs. Estimated time: 10-12 minutes.
"""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.preprocessing import OrdinalEncoder
import matplotlib.pyplot as plt

# -----------------------------------------------------------------
# 1. THE LABELED DATA
# -----------------------------------------------------------------
data = pd.DataFrame({
    "outlook":     ["sunny", "sunny", "overcast", "rain", "rain", "rain",
                     "overcast", "sunny", "sunny", "rain", "sunny",
                     "overcast", "overcast", "rain"],
    "temperature": ["hot", "hot", "hot", "mild", "cool", "cool", "cool",
                     "mild", "cool", "mild", "mild", "mild", "hot", "mild"],
    "humidity":    ["high", "high", "high", "high", "normal", "normal",
                     "normal", "high", "normal", "normal", "normal",
                     "high", "normal", "high"],
    "windy":       [False, True, False, False, False, True, True, False,
                     False, False, True, True, False, True],
    "play_tennis": ["no", "no", "yes", "yes", "yes", "no", "yes", "no",
                     "yes", "yes", "yes", "yes", "yes", "no"],
})

print("Training data (this is what makes it SUPERVISED learning:")
print("every row has an input AND the correct answer/label):\n")
print(data)

# -----------------------------------------------------------------
# 2. TODO #1: Separate inputs (features) from the label (target)
# -----------------------------------------------------------------
# The model needs to learn a function: features -> label
# X = the columns the model is allowed to look at
# y = the column it's trying to predict
X = data.drop(columns=["play_tennis"])   # TODO: is this right? check it.
y = data["play_tennis"]                  # TODO: is this right? check it.

# Decision trees in sklearn need numbers, not text, so we encode.
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(X)

print() 

# -----------------------------------------------------------------
# 3. TODO #2: Create and train ("fit") the model
# -----------------------------------------------------------------
# .fit(X, y) is the moment "learning" happens: the tree searches for
# the sequence of yes/no questions about X that best predicts y.
clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X_encoded, y)          # TODO: call fit with the right arguments

# -----------------------------------------------------------------
# 4. Look at what it learned
# -----------------------------------------------------------------
feature_names = list(X.columns)
print("\nLearned decision rules:\n")
print(export_text(clf, feature_names=feature_names))

plt.figure(figsize=(10, 6))
plot_tree(clf, feature_names=feature_names, class_names=clf.classes_,
          filled=True, rounded=True, fontsize=9)
plt.title("Decision Tree: Should I Play Tennis?")
plt.tight_layout()
plt.savefig("tennis_tree.png", dpi=150)
print("\nSaved a picture of the tree to tennis_tree.png")

# -----------------------------------------------------------------
# 5. TODO #3: Predict on a NEW day the model has never seen
# -----------------------------------------------------------------
# This is the payoff of supervised learning: generalizing to new,
# unlabeled examples using the pattern learned from labeled ones.
new_day = pd.DataFrame({
    "outlook": ["sunny"],
    "temperature": ["cool"],
    "humidity": ["normal"],
    "windy": [True],
})
new_day_encoded = encoder.transform(new_day)
prediction = clf.predict(new_day_encoded)   # TODO: predict on new_day_encoded

print(f"\nNew day: {new_day.to_dict(orient='records')[0]}")
print(f"Prediction: play_tennis = {prediction[0]}")

# -----------------------------------------------------------------
# 6. STRETCH GOAL (if time remains)
# -----------------------------------------------------------------
# Try changing max_depth to 1, then to 10. Re-run and compare the
# tree diagrams and the training accuracy. What happens? Why?
accuracy = clf.score(X_encoded, y)
print(f"Training accuracy: {accuracy:.2%}")

# Lab 3 Results
# Max depth 1: 64.29%
# Max depth 3: 85.71%
# Max depth 10: 100.00%

# Reflection Questions

# 1. What makes this supervised learning?
# The model is given data that already has correct answers.
# It uses these answers to learn and make new predictions.

# 2. Could the tree use a useless feature?
# Yes, it could find a random pattern in the training data.
# If the feature is not useful, it may not appear in the tree.

# 3. Why might a deeper tree be worse?
# A deeper tree could memorize the training data instead
# of learning patterns that work on new data.

# 4. Another real-world example?
# Predicting if a student will pass an exam.
# Features: hours studied, attendance, and assignments.
# Label: pass or fail.

# Iris Flower Dataset
from sklearn.datasets import load_iris

iris = load_iris()

data = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

data["species"] = iris.target_names[iris.target]

X = data.drop(columns=["species"])
y = data["species"]

clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X, y)

print("\nIris Decision Tree:")
print(export_text(clf, feature_names=list(X.columns)))

plt.figure(figsize=(12, 8))
plot_tree(clf, feature_names=list(X.columns),
          class_names=clf.classes_, filled=True, rounded=True)
plt.title("Iris Flower Decision Tree")
plt.tight_layout()
plt.savefig("iris_tree.png", dpi=150)

new_flower = pd.DataFrame({
    "sepal length (cm)": [6],
    "sepal width (cm)": [3],
    "petal length (cm)": [5],
    "petal width (cm)": [2],
})

prediction = clf.predict(new_flower)

print(f"Prediction: species = {prediction[0]}")
print(f"Training accuracy: {clf.score(X, y):.2%}")