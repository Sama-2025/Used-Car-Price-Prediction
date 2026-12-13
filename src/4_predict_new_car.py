import joblib
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Load the pre-trained model pipeline
model = joblib.load(ROOT_DIR / 'output' / 'car_price_model.pkl')

# Define new unseen car to predict
new_cars = pd.DataFrame([
    {
        'year': 2018,
        'km_driven': 35000,
        'mileage_num': 20.5,
        'engine_cc': 1197.0,
        'max_power_bhp': 82.0,
        'seats': 5.0,
        'fuel': 'Petrol',
        'seller_type': 'Individual',
        'transmission': 'Manual',
        'owner': 'First Owner',
        'brand': 'Maruti',
    }
])

# Predict directly using the saved pipeline
predicted_prices = model.predict(new_cars)

print('--- New Car Details ---')
print(new_cars.to_string(index=False))

for i, price in enumerate(predicted_prices, start=1):
    print(f'\nCar {i} Predicted Selling Price: {price:,.2f}')