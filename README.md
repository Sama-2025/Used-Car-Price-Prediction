# 🚗 Used Car Price Prediction

A Machine Learning regression project that predicts the selling price of used cars based on their specifications and features. The project includes a complete data science workflow, from data exploration and preprocessing to model training, evaluation, and an interactive web application built with Streamlit.

## 📌 Project Overview

The main goal of this project is to develop a predictive model that estimates the selling price of a used car using important features such as its brand, manufacturing year, mileage, engine capacity, maximum power, fuel type, transmission, and ownership history.

The project follows a structured Machine Learning pipeline and provides an interactive interface where users can enter car specifications and receive an estimated selling price.

## 🎯 Project Objectives

- Explore and understand the used cars dataset.
- Identify and handle missing values and duplicate records.
- Extract useful features from existing columns.
- Perform data cleaning and preprocessing.
- Identify outliers and select relevant features.
- Build and train a Machine Learning regression model.
- Evaluate model performance using regression metrics.
- Develop an interactive web application for price prediction.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Data preprocessing and Machine Learning |
| Joblib | Saving the trained model |
| Streamlit | Interactive web application |

## 📊 Dataset Overview

The project uses a used cars dataset containing **8,128 records and 13 columns**.

The dataset includes information about:

- Car name and manufacturing year.
- Selling price and kilometers driven.
- Fuel type and seller type.
- Transmission and ownership history.
- Mileage, engine capacity, and maximum power.
- Number of seats.

### Initial Data Exploration

The Exploratory Data Analysis (EDA) phase identified:

- 8,128 total records.
- 13 original columns.
- 1,202 duplicate records.
- Missing values in mileage, engine, maximum power, torque, and seats.
- Different numerical and categorical feature types.

## ⚙️ Project Workflow

### 1. Exploratory Data Analysis

The dataset was explored to understand its structure and identify potential data quality issues.

This phase included:

- Dataset dimensions and data types.
- Missing values analysis.
- Duplicate records detection.
- Statistical summaries.
- Numerical feature distributions.
- Relationships between car features and selling prices.

### 2. Data Cleaning and Preprocessing

The data preparation phase included:

- Removing duplicate records.
- Extracting car brands from car names.
- Grouping less frequent brands into an "Other" category.
- Extracting numerical values from mileage, engine, and maximum power.
- Handling missing values using appropriate imputation techniques.
- Identifying outliers while retaining the detected records.
- Selecting relevant features for model training.

After preprocessing, the dataset contained **6,926 records and 12 columns**, with no remaining missing values in the selected features.

### 3. Model Training

A **Random Forest Regressor** was selected for predicting used car prices.

The preprocessing pipeline includes:

**Numerical Features:**
- Median imputation for missing values.
- Standard scaling.

**Categorical Features:**
- Most frequent imputation.
- One-Hot Encoding.

The prepared dataset was divided into training and testing sets:

- Training set: 5,540 records (80%).
- Testing set: 1,386 records (20%).

The complete preprocessing and model training workflow was implemented using Scikit-learn.

### 4. Model Evaluation

The model was evaluated on unseen testing data using four regression metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

#### Evaluation Results

| Metric | Result |
|---|---:|
| MAE | 73,059.60 |
| MSE | 16,778,042,901.85 |
| RMSE | 129,530.08 |
| R² Score | 0.9235 |

The model achieved an R² score of **0.9235**, indicating that it explains approximately 92.35% of the variation in selling prices in the test dataset.

### 5. New Car Price Prediction

The trained model was used to predict the selling price of a sample car.

**Sample Car Specifications:**

| Feature | Value |
|---|---|
| Year | 2018 |
| Brand | Maruti |
| Fuel | Petrol |
| Transmission | Manual |
| Owner | First Owner |
| Kilometers Driven | 35,000 |
| Mileage | 20.5 |
| Engine | 1197 CC |
| Maximum Power | 82 BHP |
| Seats | 5 |

**Predicted Selling Price: 509,709.95**

### 6. Interactive Web Application

The project includes a Streamlit web application that allows users to:

- Enter used car specifications.
- Select categorical car features.
- Provide numerical specifications.
- Generate an estimated selling price.
- Interact with the prediction system through a simple interface.

## 📁 Project Structure

```text
Car_Price_Prediction/
│
├── assets/
│   └── car_bg.jpg
│
├── data/
│   └── used_cars.csv
│
├── output/
│   ├── cleaned_cars.csv
│   └── car_price_model.pkl
│
├── src/
│   ├── 1_explore_data.py
│   ├── 2_clean_and_prep.py
│   ├── 3_train_evaluate.py
│   ├── 4_predict_new_car.py
│   ├── main.py
│   └── gui.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_LINK
```

### 2. Navigate to the Project Directory

```bash
cd Car_Price_Prediction
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ How to Run the Project

### Run the Complete Machine Learning Pipeline

From the project root directory, execute:

```bash
python src/main.py
```

This runs the following scripts in sequence:

1. Exploratory Data Analysis.
2. Data Cleaning and Preparation.
3. Model Training and Evaluation.
4. New Car Price Prediction.

### Launch the Streamlit Application

Run:

```bash
streamlit run src/gui.py
```

The application will open in your default web browser, allowing you to enter car specifications and obtain a predicted selling price.

## 🧠 Machine Learning Algorithm

### Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple Decision Trees to generate predictions.

Each tree produces its own prediction, and the algorithm combines these predictions to produce the final result.

It was selected for this project because it can capture complex, non-linear relationships between car specifications and selling prices.

## 🔮 Future Improvements

- Experiment with additional regression algorithms.
- Perform hyperparameter tuning.
- Improve feature selection.
- Compare model performance across different algorithms.
- Enhance the Streamlit interface.
- Deploy the application online.

## 👩‍💻 Author

Developed as a Machine Learning project focused on used car price prediction.

