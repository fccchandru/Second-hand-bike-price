import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib
#step:1
data = pd.read_csv("bike_prices.csv")
#step:2
X = data[['brand', 'year', 'engine', 'mileage']]
y = data['price']
#separate data
categorical_features = ['brand']4
numeric_features = ['year', 'engine', 'mileage']
#step:3 preprocessing(change char to number)
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', 'passthrough', numeric_features)
    ]
)+

model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)
score = model.score(X_test, y_test)

print(f"Model R^2 Score: {score:.2f}")

# Save pipeline
joblib.dump(model, "bike_model.pkl")
print("Model saved as bike_model.pkl")
