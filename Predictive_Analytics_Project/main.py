import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
data = pd.read_csv("superstore.csv")
X = data[['Sales', 'Quantity', 'Discount']]
y = data['Profit']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
future_data = pd.DataFrame({
    'Sales': [500, 1200, 300],
    'Quantity': [5, 10, 2],
    'Discount': [0.1, 0.2, 0.05]
})
future_predictions = model.predict(future_data)
print("Future Profit Predictions:\n")
for i, prediction in enumerate(future_predictions):
    print(f"Prediction {i+1}: {prediction}")