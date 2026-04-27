from sklearn.datasets import fetch_california_housing # [cite: 6]
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = fetch_california_housing()

# Features include: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude & Longitude [cite: 8, 9, 10, 11, 12]
X = data.data  
y = data.target # Target: Price [cite: 13]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
predictions = model.predict(X_test)
print(f"Mean Squared Error: {mean_squared_error(y_test, predictions)}")