# -------------------------------
# Career Prediction Model Training
# -------------------------------

import pandas as pd
import pickle
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree


# 1. Load Dataset
data = pd.read_csv("career_dataset.csv")


# 2. Initialize Label Encoders
le_interest = LabelEncoder()
le_skill = LabelEncoder()
le_career = LabelEncoder()


# 3. Encode Required Columns
data["Interest"] = le_interest.fit_transform(data["Interest"])
data["Skill"] = le_skill.fit_transform(data["Skill"])
data["Career"] = le_career.fit_transform(data["Career"])


# 4. Define Features and Target
X = data[["Interest", "Skill"]]
y = data["Career"]


# 5. Train Decision Tree Model
model = DecisionTreeClassifier()
model.fit(X, y)


# 6. Save Model and Encoders
pickle.dump(model, open("career_model.pkl", "wb"))
pickle.dump(le_interest, open("le_interest.pkl", "wb"))
pickle.dump(le_skill, open("le_skill.pkl", "wb"))
pickle.dump(le_career, open("le_career.pkl", "wb"))

print("✅ Model trained successfully using Interest and Skill")


# 7. Visualize Decision Tree (for report)
plt.figure(figsize=(16, 8))
plot_tree(
    model,
    feature_names=["Interest", "Skill"],
    class_names=le_career.classes_,
    filled=True
)
plt.title("Decision Tree Classifier for Career Prediction")
plt.show()
