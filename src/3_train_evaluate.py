import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load cleaned dataset
cars_df = pd.read_csv(ROOT_DIR / 'output' / 'cleaned_cars.csv')

# Separate features and target
X = cars_df.drop(columns=['selling_price'])
y = cars_df['selling_price']

# Define numerical and categorical columns
numeric_cols = [
    'year',
    'km_driven',
    'mileage_num',
    'engine_cc',
    'max_power_bhp',
    'seats'
]

categorical_cols = [
    'fuel',
    'seller_type',
    'transmission',
    'owner',
    'brand'
]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(f'Training samples: {len(X_train)} | Testing samples: {len(X_test)}')

# Preprocessing for numerical features
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Preprocessing for categorical features
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', drop='first'))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, categorical_cols)
])

# Create the complete model pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Train the model
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print('\n--- Model Evaluation Metrics ---')
print(f'MAE  : {mae:,.2f}')
print(f'MSE  : {mse:,.2f}')
print(f'RMSE : {rmse:,.2f}')
print(f'R2   : {r2:.4f}')

# Save trained pipeline for prediction and GUI
output_dir = ROOT_DIR / 'output'
output_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(model, output_dir / 'car_price_model.pkl')
print('\nTrained model pipeline saved as car_price_model.pkl')

# Visualize Actual vs Predicted Prices
plt.figure(figsize=(7, 5))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.5,
    color='steelblue',
    label='Predicted vs Actual'
)

min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    'r--',
    linewidth=2,
    label='Ideal Fit'
)

plt.title('Actual vs. Predicted Selling Price')
plt.xlabel('Actual Selling Price')
plt.ylabel('Predicted Selling Price')
plt.legend()
plt.tight_layout()
plt.show()