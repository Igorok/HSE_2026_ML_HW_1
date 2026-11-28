import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car Price Predictor", layout="wide")
st.title("Предсказание стоимости автомобилей")

ARTIFACT_PATH = "./ridge_car_price_model.pickle"

@st.cache_resource
def load_artifact(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


artifact = load_artifact(ARTIFACT_PATH)
model = artifact["model"]
scaler = artifact["scaler"]
feature_names = artifact["feature_names"]

def predict_from_ohe_df(df_ohe: pd.DataFrame) -> np.ndarray:
    aligned = df_ohe.reindex(columns=feature_names, fill_value=0.0)
    scaled = pd.DataFrame(scaler.transform(aligned), columns=feature_names)
    return model.predict(scaled)


tab_eda, tab_pred, tab_weights = st.tabs(["EDA", "Предсказание", "Веса модели"])


with tab_eda:
    st.subheader("Исследовательский анализ данных")
    uploaded_eda = st.file_uploader("Загрузите CSV для EDA (опционально)", type=["csv"], key="eda_csv")
    df_eda = None
    if uploaded_eda is not None:
        df_eda = pd.read_csv(uploaded_eda)
    else:
        for candidate in ["train.csv", "cars_train.csv", "data/train.csv"]:
            try:
                df_eda = pd.read_csv(candidate)
                break
            except FileNotFoundError:
                continue

    if df_eda is not None:
        num_cols = df_eda.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            col_choice = st.selectbox("Числовой признак для распределения", num_cols)
            st.bar_chart(df_eda[col_choice].dropna().value_counts().head(30))
        st.dataframe(df_eda.head(10), width="stretch")
    else:
        st.info("CSV с данными не найден в папке репозитория — можно загрузить его выше.")

with tab_pred:
    st.subheader("Инференс модели")
    mode = st.radio("Способ ввода", ["Ручной ввод", "Загрузка CSV"], horizontal=True)

    if mode == "Ручной ввод":
        c1, c2, c3 = st.columns(3)
        with c1:
            year = st.number_input("Год выпуска (year)", min_value=1990, max_value=2026, value=2015)
            km_driven = st.number_input("Пробег (km_driven)", min_value=0, max_value=3_000_000, value=70_000, step=5_000)
        with c2:
            mileage = st.number_input("Расход / mileage", min_value=0.0, max_value=60.0, value=19.5, step=0.5)
            engine = st.number_input("Объём двигателя (engine)", min_value=500, max_value=6000, value=1248, step=50)
        with c3:
            max_power = st.number_input("Мощность (max_power)", min_value=20.0, max_value=600.0, value=85.0, step=5.0)
            transmission_manual = st.selectbox("Коробка передач", ["Manual", "Automatic"]) == "Manual"

        # Собираем строку под ожидаемые колонки OHE; остальные дамми-колонки остаются 0.0
        row = {col: 0.0 for col in feature_names}
        mapping = {
            "num__year": float(year),
            "num__km_driven": float(km_driven),
            "num__mileage": float(mileage),
            "num__engine": float(engine),
            "num__max_power": float(max_power),
            "cat__transmission_Manual": 1.0 if transmission_manual else 0.0,
        }
        for k, v in mapping.items():
            if k in row:
                row[k] = v

        if st.button("Рассчитать цену", type="primary"):
            pred_price = predict_from_ohe_df(pd.DataFrame([row]))[0]
            st.success(f"Прогнозируемая цена: {pred_price:,.0f}")
    else:
        uploaded_pred = st.file_uploader("Загрузите CSV с признаками", type=["csv"], key="pred_csv")
        if uploaded_pred is not None:
            df_in = pd.read_csv(uploaded_pred)
            preds = predict_from_ohe_df(df_in)
            out = df_in.copy()
            out["predicted_price"] = np.round(preds, 2)
            st.dataframe(out.head(20), width="stretch")

with tab_weights:
    st.subheader("Коэффициенты Ridge-регрессии (после StandardScaler)")

    estimator = getattr(model, "best_estimator_", model)
    coefs = pd.Series(estimator.coef_, index=feature_names)

    top_n = st.slider("Сколько признаков показать (по модулю веса)", min_value=5, max_value=len(coefs), value=min(12, len(coefs)))
    top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(top_n)
    st.bar_chart(top_coefs)
    st.dataframe(top_coefs.rename("weight").round(2), width="stretch")
