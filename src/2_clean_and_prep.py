import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Load raw dataset
cars_df = pd.read_csv(ROOT_DIR / 'data' / 'used_cars.csv')
print('Starting rows:', len(cars_df))

# Remove duplicate rows
cars_df = cars_df.drop_duplicates().reset_index(drop=True)
print('Rows after removing duplicates:', len(cars_df))

# Extract car brand & group rare brands into 'Other'
cars_df['brand'] = cars_df['name'].astype('string').str.split().str[0]
brand_counts = cars_df['brand'].value_counts()
rare_brands = brand_counts[brand_counts < 10].index
cars_df['brand'] = cars_df['brand'].replace(rare_brands, 'Other')

# Extract numeric values from text columns
cars_df['mileage_num'] = pd.to_numeric(
    cars_df['mileage'].astype(str).str.extract(r'([0-9.]+)')[0],
    errors='coerce'
)

cars_df['engine_cc'] = pd.to_numeric(
    cars_df['engine'].astype(str).str.extract(r'([0-9.]+)')[0],
    errors='coerce'
)

cars_df['max_power_bhp'] = pd.to_numeric(
    cars_df['max_power'].astype(str).str.extract(r'([0-9.]+)')[0],
    errors='coerce'
)

# Convert other numeric columns
numeric_cols = [
    'year',
    'km_driven',
    'seats',
    'selling_price'
]

for col in numeric_cols:
    cars_df[col] = pd.to_numeric(cars_df[col], errors='coerce')

# Select useful features
selected_features = [
    'year',
    'km_driven',
    'mileage_num',
    'engine_cc',
    'max_power_bhp',
    'seats',
    'fuel',
    'seller_type',
    'transmission',
    'owner',
    'brand'
]

target_col = 'selling_price'

# Keep selected features and target
cleaned_df = cars_df[selected_features + [target_col]].copy()

# Remove rows with missing target values
cleaned_df = cleaned_df.dropna(subset=[target_col]).reset_index(drop=True)

# Handle missing values (Median for numerical, Mode for categorical)
num_feature_cols = ['year', 'km_driven', 'mileage_num', 'engine_cc', 'max_power_bhp', 'seats']
cat_feature_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand']

for col in num_feature_cols:
    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())

for col in cat_feature_cols:
    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mode()[0])

print('\nMissing values after imputation:')
print(cleaned_df.isnull().sum())

# Check outliers
for col in ['selling_price', 'km_driven']:
    q1 = cleaned_df[col].quantile(0.25)
    q3 = cleaned_df[col].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers_count = (
        (cleaned_df[col] < lower_bound) |
        (cleaned_df[col] > upper_bound)
    ).sum()

    print(f'{col} outliers (kept): {outliers_count}')

# Save cleaned dataset
output_dir = ROOT_DIR / 'output'
output_dir.mkdir(parents=True, exist_ok=True)

cleaned_df.to_csv(output_dir / 'cleaned_cars.csv', index=False)

print('\nCleaned dataset saved successfully!')
print('Final shape:', cleaned_df.shape)