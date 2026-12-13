import base64
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
# Get the main project directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Page configuration
st.set_page_config(
    page_title="Used Car Valuation Studio",
    page_icon="🚗",
    layout="wide",
)


def get_base64_image(image_path: str):
    path = Path(image_path)
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    return None


bg_image_path = ROOT_DIR / "assets" / "car_bg.jpg"

bg_base64 = get_base64_image(bg_image_path)

if bg_base64:
    bg_css = f"""
        background-image: linear-gradient(
            rgba(8, 12, 20, 0.78),
            rgba(8, 12, 20, 0.88)
        ), url("data:image/jpeg;base64,{bg_base64}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    """
else:
    # Fallback luxury automotive background if car_bg.jpg is not placed in the folder yet
    bg_css = """
        background-image: linear-gradient(
            rgba(8, 12, 20, 0.82),
            rgba(8, 12, 20, 0.92)
        ), url("https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=1920&q=80");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    """

st.markdown(
    f"""
    <style>
        .stApp {{
            {bg_css}
            color: #F8FAFC;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }}

        /* Hide default Streamlit header bar for cleaner look */
        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        /* Top Hero Banner */
        .car-hero {{
            background: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(245, 158, 11, 0.35);
            border-radius: 18px;
            padding: 24px 30px;
            margin-bottom: 24px;
            box-shadow: 0 14px 35px rgba(0, 0, 0, 0.45);
        }}
        .car-hero-badge {{
            display: inline-block;
            background: rgba(245, 158, 11, 0.16);
            color: #FBBF24;
            border: 1px solid rgba(245, 158, 11, 0.4);
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 10px;
        }}
        .car-hero-title {{
            font-size: 32px;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0 0 6px 0;
        }}
        .car-hero-desc {{
            font-size: 14px;
            color: #CBD5E1;
            margin: 0;
        }}

        /* Glassy Section Headers */
        .glass-panel-header {{
            background: rgba(15, 23, 42, 0.78);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-left: 4px solid #F59E0B;
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 14px;
            font-size: 16px;
            font-weight: 700;
            color: #F8FAFC;
        }}

        /* Input labels & fields readability over photo */
        label, .stSelectbox label, .stNumberInput label {{
            color: #E2E8F0 !important;
            font-weight: 600 !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: rgba(15, 23, 42, 0.82) !important;
            border-color: rgba(148, 163, 184, 0.35) !important;
            color: #FFFFFF !important;
            border-radius: 10px !important;
        }}

        /* Predict Button */
        div.stButton > button {{
            width: 100%;
            background: linear-gradient(90deg, #F59E0B 0%, #EA580C 100%);
            color: #FFFFFF;
            font-weight: 800;
            font-size: 17px;
            border: none;
            border-radius: 12px;
            padding: 14px 24px;
            margin-top: 16px;
            box-shadow: 0 10px 25px rgba(234, 88, 12, 0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        div.stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 14px 30px rgba(245, 158, 11, 0.45);
            color: #FFFFFF;
        }}

        /* Result Card */
        .result-card {{
            background: rgba(15, 23, 42, 0.85);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(16, 185, 129, 0.45);
            border-radius: 18px;
            padding: 22px 26px;
            margin-top: 20px;
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.5);
        }}
        [data-testid="stMetricValue"] {{
            color: #34D399 !important;
            font-size: 28px !important;
            font-weight: 800 !important;
        }}
        [data-testid="stMetricLabel"] {{
            color: #94A3B8 !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Hero Banner
st.markdown(
    """
    <div class="car-hero">
        <div class="car-hero-badge">AUTOMOTIVE ML • REGRESSION TASK</div>
        <div class="car-hero-title">🏎️ Used Car Resale Price Estimator</div>
        <div class="car-hero-desc">Configure vehicle history, mileage, and engine specifications to predict fair market value.</div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_and_train_model():
    cars_df = pd.read_csv(
    ROOT_DIR / "data" / "used_cars.csv"
    ).drop_duplicates().reset_index(drop=True)
    cars_df["brand"] = cars_df["name"].astype(str).str.split().str[0]

    cars_df["mileage_num"] = pd.to_numeric(
        cars_df["mileage"].astype(str).str.extract(r"([0-9.]+)")[0],
        errors="coerce",
    )
    cars_df["engine_cc"] = pd.to_numeric(
        cars_df["engine"].astype(str).str.extract(r"([0-9.]+)")[0],
        errors="coerce",
    )
    cars_df["max_power_bhp"] = pd.to_numeric(
        cars_df["max_power"].astype(str).str.extract(r"([0-9.]+)")[0],
        errors="coerce",
    )

    cars_df = cars_df.dropna(
        subset=["mileage_num", "engine_cc", "max_power_bhp", "seats"]
    ).reset_index(drop=True)

    for col in ["selling_price", "km_driven"]:
        q1 = cars_df[col].quantile(0.25)
        q3 = cars_df[col].quantile(0.75)
        iqr = q3 - q1
        cars_df = cars_df[
            (cars_df[col] >= q1 - 1.5 * iqr) & (cars_df[col] <= q3 + 1.5 * iqr)
        ]

    cars_df = cars_df.reset_index(drop=True)

    top_brands = cars_df["brand"].value_counts().nlargest(10).index
    cars_df["brand"] = cars_df["brand"].where(
        cars_df["brand"].isin(top_brands), "Other"
    )

    selected_features = [
        "year",
        "km_driven",
        "mileage_num",
        "engine_cc",
        "max_power_bhp",
        "seats",
        "fuel",
        "seller_type",
        "transmission",
        "owner",
        "brand",
    ]

    X_all = cars_df[selected_features].copy()
    y_all = cars_df["selling_price"].copy()

    cat_cols = ["fuel", "seller_type", "transmission", "owner", "brand"]
    num_cols = ["year", "km_driven", "mileage_num", "engine_cc", "max_power_bhp", "seats"]

    X_encoded = pd.get_dummies(X_all, columns=cat_cols, drop_first=True)
    scaler = StandardScaler()
    X_encoded[num_cols] = scaler.fit_transform(X_encoded[num_cols])

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_encoded, y_all)

    return X_all, X_encoded.columns.tolist(), scaler, model, list(top_brands)


X_all, feature_columns, scaler, model, top_brands = load_and_train_model()

# Two-Column Input Layout
left_col, right_col = st.columns(2, gap="large")

with left_col:
    st.markdown('<div class="glass-panel-header">📋 Vehicle & Ownership Info</div>', unsafe_allow_html=True)
    brand_options = top_brands + ["Other"]
    brand = st.selectbox("Brand", brand_options)
    year = st.number_input("Manufacturing Year", min_value=1990, max_value=2025, value=2018)
    km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=500000, value=35000, step=1000)
    owner = st.selectbox(
        "Owner Type",
        ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
    )
    seller_type = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])

with right_col:
    st.markdown('<div class="glass-panel-header">⚙️ Engine & Performance Specs</div>', unsafe_allow_html=True)
    fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
    engine_cc = st.number_input("Engine Capacity (CC)", min_value=500.0, max_value=5000.0, value=1197.0, step=50.0)
    max_power_bhp = st.number_input("Max Power (bhp)", min_value=20.0, max_value=500.0, value=82.0, step=1.0)
    mileage_num = st.number_input("Mileage (kmpl / km/kg)", min_value=5.0, max_value=45.0, value=20.5, step=0.5)
    seats = st.selectbox("Number of Seats", [2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 14.0], index=2)

# Prediction Action
if st.button("🚀 Estimate Resale Price"):
    new_car = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage_num": mileage_num,
        "engine_cc": engine_cc,
        "max_power_bhp": max_power_bhp,
        "seats": seats,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "brand": brand,
    }])

    combined = pd.concat([X_all, new_car], ignore_index=True)
    combined_encoded = pd.get_dummies(
        combined,
        columns=["fuel", "seller_type", "transmission", "owner", "brand"],
        drop_first=True,
    )
    new_car_ready = combined_encoded.iloc[[-1]].reindex(columns=feature_columns, fill_value=0)

    num_cols = ["year", "km_driven", "mileage_num", "engine_cc", "max_power_bhp", "seats"]
    new_car_ready[num_cols] = scaler.transform(new_car_ready[num_cols])

    pred_price = model.predict(new_car_ready)[0]

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Predicted Selling Price", f"{pred_price:,.2f}")
    with c2:
        st.metric("Value in Lakhs", f"{pred_price / 100000:.2f} L")
    with c3:
        st.metric("Car Model", f"{year} {brand}")
    st.caption(f"Summary: {transmission} • {fuel} • {km_driven:,} km • {owner} • {seller_type}")
    st.markdown("</div>", unsafe_allow_html=True)