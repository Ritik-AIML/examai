from sklearn.datasets import load_breast_cancer # [cite: 19]
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = load_breast_cancer()

# Features include: Radius, Texture, Perimeter, Area, Smoothness [cite: 21, 22, 23, 24, 25]
X = data.data
y = data.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model (increased max_iter for convergence)
model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

# Predict and evaluate
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions)}")