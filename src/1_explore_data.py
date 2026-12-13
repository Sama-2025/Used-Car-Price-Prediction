import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Load dataset
cars_df = pd.read_csv(ROOT_DIR / 'data' / 'used_cars.csv')

print('Shape (rows, columns):', cars_df.shape)
print('\nColumn data types:')
print(cars_df.dtypes)

print('\nMissing values per column:')
print(cars_df.isnull().sum())

print('\nDuplicate rows count:', cars_df.duplicated().sum())

print('\nSummary statistics for numeric columns:')
print(cars_df.describe())

# Plot 1: Distribution of car selling price
plt.figure(figsize=(8, 4))
sns.histplot(cars_df['selling_price'], bins=40, kde=True)
plt.title('Distribution of Used Car Selling Price')
plt.xlabel('Selling Price')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Plot 2: Average selling price by fuel type
avg_price_fuel = cars_df.groupby('fuel')['selling_price'].mean().sort_values(ascending=False)
plt.figure(figsize=(7, 4))
sns.barplot(x=avg_price_fuel.index, y=avg_price_fuel.values)
plt.title('Average Selling Price by Fuel Type')
plt.xlabel('Fuel Type')
plt.ylabel('Average Selling Price')
plt.tight_layout()
plt.show()