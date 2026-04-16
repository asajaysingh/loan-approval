import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the dataset
df = pd.read_csv('data.csv')

X = df[['income', 'credit_score', 'debt']]
y = df['approved']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy_score = accuracy_score(y_test, y_pred)

importance = model.feature_importances_
features = ["income", "credit_score", "debt"]

plt.bar(features, importance)
plt.title("Feature Importance")
plt.show()

