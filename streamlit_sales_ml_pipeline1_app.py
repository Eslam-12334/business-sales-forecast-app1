"""
Streamlit app: Sales prediction ML pipeline
(OneHotEncoder kwargs fixed: use sparse_output=False)
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib

st.set_page_config(page_title="Sales Prediction ML Pipeline", layout="wide")
st.title("📊 Sales Prediction — ML Pipeline (Streamlit)")
st.markdown("تطبيق Streamlit يقوم بتنظيف البيانات، تدريب نماذج، وتوليد توقعات للمبيعات.")

# Sidebar Settings
st.sidebar.header("⚙️ Settings")
test_size = st.sidebar.slider("Test set size (fraction)", min_value=0.05, max_value=0.4, value=0.2, step=0.05)
random_state = st.sidebar.number_input("Random state (seed)", value=42, step=1)
n_estimators = st.sidebar.slider("Trees for ensemble models", min_value=50, max_value=500, value=100, step=50)

# Load Data Automatically from Local Path
local_path = "1- Raw Data - Business Data Set.xlsx"


@st.cache_data
def load_excel_from_path(path):
    try:
        df = pd.read_excel(path)
        return df
    except Exception as e:
        st.error(f"❌ Failed to read local file: {e}")
        return None

df = load_excel_from_path(local_path)

if df is None:
    st.error("⚠️ Could not load the Excel file. Please check the path.")
    st.stop()

st.success(f"✅ Loaded data successfully from local path: {local_path}")
st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
st.dataframe(df.head(200))

# Auto-detect target column (sales)
candidate_names = ['sales','sale','revenue','target','y','amount','total','quantity',
                   'مبيعات','مبلغ','الربح','المبيعات','الاجمالي','الكمية','المبلغ']
cols_lower = [c.lower() for c in df.columns.astype(str)]
detected_target = None
for cand in candidate_names:
    for i,c in enumerate(cols_lower):
        if cand in c:
            detected_target = df.columns[i]
            break
    if detected_target is not None:
        break

if detected_target:
    st.sidebar.success(f"Auto-detected target column: {detected_target}")
else:
    st.sidebar.warning("No obvious sales column detected. Please pick one.")

target_col = st.sidebar.selectbox("Select target column (what to predict)", options=[None] + list(df.columns),
                                  index=list(df.columns).index(detected_target) + 1 if detected_target else 0)
if target_col is None:
    st.warning("Select a target column to continue")
    st.stop()

# Cleaning Function
@st.cache_data
def clean_and_feature_engineer(df, target_col):
    df = df.copy()
    df = df.drop_duplicates()
    # Parse date columns
    date_cols = [c for c in df.columns if 'date' in c.lower() or 'تاريخ' in c]
    for c in date_cols:
        df[c] = pd.to_datetime(df[c], errors='coerce')
        df[f"{c}_year"] = df[c].dt.year
        df[f"{c}_month"] = df[c].dt.month
        df[f"{c}_dayofweek"] = df[c].dt.dayofweek
    df = df.drop(columns=date_cols, errors='ignore')
    # Remove missing targets
    df = df[~df[target_col].isna()]
    # Reduce categorical cardinality
    for col in df.select_dtypes(include=['object','category']).columns:
        top_k = df[col].astype(str).value_counts().nlargest(20).index
        df[col] = df[col].astype(str).where(df[col].astype(str).isin(top_k), other='OTHER')
    return df

with st.spinner("🧹 Cleaning and preparing data..."):
    df_clean = clean_and_feature_engineer(df, target_col)

st.subheader("Cleaned data preview")
st.write(f"Rows: {df_clean.shape[0]}, Columns: {df_clean.shape[1]}")
st.dataframe(df_clean.head())

# Prepare data
y = df_clean[target_col]
X = df_clean.drop(columns=[target_col])
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=['object','category','bool']).columns.tolist()

# NOTE: use sparse_output=False to be compatible with newer scikit-learn
numeric_transformer = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
cat_transformer = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])

preprocessor = ColumnTransformer([('num', numeric_transformer, numeric_features),
                                  ('cat', cat_transformer, categorical_features)],
                                 remainder='drop')

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=n_estimators, random_state=random_state)
}

if st.button("🚀 Start Training"):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    results = []
    preds_dict = {}
    fitted_models = {}

    for name, model in models.items():
        with st.spinner(f"Training {name}..."):
            pipe = Pipeline([('preprocessor', preprocessor), ('estimator', model)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            mae = mean_absolute_error(y_test, preds)
            mse = mean_squared_error(y_test, preds)
            rmse = np.sqrt(mse)

            r2 = r2_score(y_test, preds)
            results.append({'Model': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2})
            preds_dict[name] = preds
            fitted_models[name] = pipe
            joblib.dump(pipe, f"model_{name.replace(' ', '_')}.joblib")

    results_df = pd.DataFrame(results).sort_values(by='RMSE')
    st.subheader("📊 Model Comparison")
    st.dataframe(results_df)

    best_model = results_df.iloc[0]['Model']
    st.success(f"🏆 Best Model: {best_model}")

    combined_test = X_test.copy()
    combined_test[target_col] = y_test.values
    for name, p in preds_dict.items():
        combined_test[f"pred_{name.replace(' ', '_')}"] = p
    combined_test.to_csv("predictions_combined.csv", index=False)
    st.success("💾 Saved predictions_combined.csv")

    for name, preds in preds_dict.items():
        fig, ax = plt.subplots()
        ax.scatter(y_test, preds, alpha=0.5)
        minv, maxv = min(y_test.min(), preds.min()), max(y_test.max(), preds.max())
        ax.plot([minv, maxv], [minv, maxv], 'r--')
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"Actual vs Predicted — {name}")
        st.pyplot(fig)

    with open("predictions_combined.csv", "rb") as f:
        st.download_button("⬇️ Download Predictions CSV", f, file_name="predictions_combined.csv")


