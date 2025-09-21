import pickle
import pandas as pd
import numpy as np
from pathlib import Path

def load_model():
    """Pipeline'ı yükle"""
    import joblib
    model_path = Path("model") / "pipe.pkl"
    pipeline = joblib.load(model_path)
    return pipeline, None

def create_sample_data():
    """Örnek veri oluştur - modelinizin beklediği formatta"""
    # Medical insurance features
    data = {
        'age': 30,
        'sex': 'male',
        'bmi': 25.5,
        'children': 1,
        'smoker': 'no',
        'region': 'northeast'
    }
    
    return pd.DataFrame([data])

def main():
    print("Pipeline yükleniyor...")
    try:
        pipeline, _ = load_model()
        print("✅ Pipeline başarıyla yüklendi")
        
        print("\nÖrnek veri oluşturuluyor...")
        X = create_sample_data()
        print(f"✅ Veri boyutu: {X.shape}")
        
        print("\nTahmin yapılıyor...")
        
        # Pipeline ile tahmin yap
        prediction = pipeline.predict(X)
        predicted_cost = float(np.array(prediction).ravel()[0])
        
        print(f"🏥 Tahmini sigorta maliyeti: ${predicted_cost:,.2f}")
        
        print("\nKullanılan özellikler:")
        print("- Yaş: 30")
        print("- Cinsiyet: Erkek")
        print("- BMI: 25.5")
        print("- Çocuk sayısı: 1")
        print("- Sigara: Hayır")
        print("- Bölge: Northeast")
        
    except Exception as e:
        print(f"❌ Hata: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
