import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ---------- Config ----------
st.set_page_config(
    page_title="Medical Insurance Cost Predictor",
    page_icon="🏥",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def load_pipeline(pipeline_path: Path):
    return joblib.load(pipeline_path)


def get_feature_columns():
    # Pipeline için gerekli sütunlar
    return [
        "age",
        "sex",
        "bmi",
        "children",
        "smoker",
        "region"
    ]


def make_input_dataframe(
    age: int,
    sex: str,
    bmi: float,
    children: int,
    smoker: str,
    region: str,
):
    # Pipeline için basit format
    data = {
        "age": int(age),
        "sex": sex,
        "bmi": float(bmi),
        "children": int(children),
        "smoker": smoker,
        "region": region
    }
    
    return pd.DataFrame([data])


def format_currency(value: float) -> str:
    try:
        return f"${value:,.0f}"
    except Exception:
        return str(value)


def main():
    st.title("🏥 Medical Insurance Cost Predictor")
    st.caption("Sağlık sigortası maliyetini tahmin etmek için basit ve modern bir arayüz.")

    pipeline_path = Path("model/pipe.pkl")
    if not pipeline_path.exists():
        st.error("Pipeline dosyası bulunamadı: pipe.pkl")
        st.stop()

    with st.spinner("Pipeline yükleniyor..."):
        pipeline = load_pipeline(pipeline_path)

    st.subheader("Kişisel Bilgiler")

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Yaş (Age)", min_value=18, max_value=100, value=30, step=1)
            bmi = st.number_input("BMI (Body Mass Index)", min_value=15.0, max_value=50.0, value=25.0, step=0.1)
            children = st.number_input("Çocuk Sayısı (Children)", min_value=0, max_value=10, value=0, step=1)

        with c2:
            sex = st.selectbox("Cinsiyet (Sex)", options=["male", "female"], index=0)
            smoker = st.selectbox("Sigara İçiyor mu? (Smoker)", options=["no", "yes"], index=0)
            region = st.selectbox("Bölge (Region)", options=["northeast", "northwest", "southeast", "southwest"], index=0)

        submitted = st.form_submit_button("Sigorta Maliyetini Tahmin Et")

    if submitted:
        try:
            X = make_input_dataframe(
                age=int(age),
                sex=sex,
                bmi=float(bmi),
                children=int(children),
                smoker=smoker,
                region=region,
            )

            
            # Pipeline ile tahmin yap
            pred = pipeline.predict(X)[0]

            st.success("Tahmin Başarılı")
            st.metric(label="Tahmini Sigorta Maliyeti", value=format_currency(pred))

            with st.expander("Girdi Özeti"):
                st.dataframe(X.T.rename(columns={0: "değer"}))

        except Exception as e:
            st.error("Tahmin sırasında bir hata oluştu. Ayrıntı için aşağıya bakın.")
            st.exception(e)


if __name__ == "__main__":
    main()


