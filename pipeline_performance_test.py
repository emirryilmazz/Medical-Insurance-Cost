# Notebook'unuzda çalıştırmak için bu kodu kopyalayın
# Yeni bir cell oluşturun ve bu kodu yapıştırın

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Pipeline'ı yükle
print("🔍 Pipeline yükleniyor...")
pipeline = joblib.load("model/pipe.pkl")
print("✅ Pipeline başarıyla yüklendi")

# Test verisi boyutunu ayarla
NUM_SAMPLES = 1000  # Bu sayıyı değiştirebilirsiniz

print(f"📊 {NUM_SAMPLES} test örneği hazırlanıyor...")

# Test verisi boyutunu kontrol et
total_samples = len(X_test)
if NUM_SAMPLES > total_samples:
    NUM_SAMPLES = total_samples
    print(f"⚠️  Sadece {total_samples} test örneği mevcut, o kadar kullanılacak")

# Rastgele test örnekleri seç
np.random.seed(42)
test_indices = np.random.choice(X_test.index, size=NUM_SAMPLES, replace=False)

# Test verilerini hazırla
X_test_sample = X_test.loc[test_indices].copy()
y_test_sample = y_test.loc[test_indices].values

# Pipeline için gerekli sütunları hazırla
# Eğer X_test'te city_grouped yoksa, city sütunundan oluştur
if 'city_grouped' not in X_test_sample.columns:
    # city sütunundan city_grouped oluştur (notebook'unuzdaki gibi)
    top_cities = X_test_sample["city"].value_counts().head(15).index
    X_test_sample["city_grouped"] = X_test_sample["city"].where(
        X_test_sample["city"].isin(top_cities), "Other"
    )

# Pipeline için gerekli sütunları seç
pipeline_columns = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "sqft_above", "sqft_basement",
    "age", "sqft_per_floor", "city_grouped"
]

# Sadece gerekli sütunları al
X_test_pipeline = X_test_sample[pipeline_columns].copy()

# waterfront'ı int'e çevir (eğer bool ise)
if X_test_pipeline['waterfront'].dtype == bool:
    X_test_pipeline['waterfront'] = X_test_pipeline['waterfront'].astype(int)

print(f"✅ Test verisi hazırlandı: {X_test_pipeline.shape}")

# Tahminler yap
print(f"🤖 {NUM_SAMPLES} tahmin yapılıyor...")
predictions = pipeline.predict(X_test_pipeline)

print(f"✅ Tahminler tamamlandı")

# Fiyat aralıklarına göre performans analizi
def analyze_performance_by_price_range(real_prices, predicted_prices, num_ranges=5):
    """Fiyat aralıklarına göre performans analizi"""
    
    # Fiyat aralıklarını oluştur
    price_percentiles = np.linspace(0, 100, num_ranges + 1)
    price_limits = np.percentile(real_prices, price_percentiles)
    
    range_results = []
    range_labels = []
    
    for i in range(num_ranges):
        low = price_limits[i]
        high = price_limits[i + 1]
        
        # Bu aralıktaki örnekleri bul
        mask = (real_prices >= low) & (real_prices < high)
        
        if np.sum(mask) > 0:
            real_range = real_prices[mask]
            pred_range = predicted_prices[mask]
            
            # Performans metrikleri hesapla
            mae = mean_absolute_error(real_range, pred_range)
            mse = mean_squared_error(real_range, pred_range)
            rmse = np.sqrt(mse)
            r2 = r2_score(real_range, pred_range)
            
            # Hata yüzdesi
            error_pct = np.mean(np.abs(pred_range - real_range) / real_range * 100)
            
            range_results.append({
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'error_pct': error_pct,
                'count': len(real_range)
            })
            
            # Aralık etiketi
            if i == num_ranges - 1:  # Son aralık
                range_labels.append(f"${low/1000:.0f}K+")
            else:
                range_labels.append(f"${low/1000:.0f}K-${high/1000:.0f}K")
    
    return range_results, range_labels

# Performans analizi yap
range_results, range_labels = analyze_performance_by_price_range(y_test_sample, predictions)

# Görselleştirme
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle(f'🏠 Pipeline Performans Analizi ({len(y_test_sample)} test örneği)', fontsize=16, fontweight='bold')

# 1. Scatter Plot - Gerçek vs Tahmin
ax1 = axes[0, 0]
ax1.scatter(y_test_sample, predictions, alpha=0.6, s=20, c='#FF6B6B')

# Mükemmel tahmin çizgisi
min_price = min(min(y_test_sample), min(predictions))
max_price = max(max(y_test_sample), max(predictions))
ax1.plot([min_price, max_price], [min_price, max_price], 'r--', alpha=0.8, linewidth=2, label='Mükemmel Tahmin')

ax1.set_xlabel('Gerçek Fiyat ($)', fontsize=12)
ax1.set_ylabel('Tahmin Edilen Fiyat ($)', fontsize=12)
ax1.set_title('Gerçek vs Tahmin Fiyatları', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Hata Dağılımı
ax2 = axes[0, 1]
errors = (predictions - y_test_sample) / y_test_sample * 100
ax2.hist(errors, bins=50, alpha=0.7, color='#4ECDC4', edgecolor='black')
ax2.axvline(0, color='red', linestyle='--', linewidth=2, label='Mükemmel Tahmin')
ax2.set_xlabel('Hata Yüzdesi (%)', fontsize=12)
ax2.set_ylabel('Frekans', fontsize=12)
ax2.set_title('Hata Dağılımı', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Fiyat Aralığına Göre Performans
ax3 = axes[1, 0]
error_percentages = [result['error_pct'] for result in range_results]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57'][:len(error_percentages)]

bars = ax3.bar(range_labels, error_percentages, color=colors, alpha=0.7)
ax3.set_ylabel('Ortalama Hata Yüzdesi (%)', fontsize=12)
ax3.set_title('Fiyat Aralığına Göre Performans', fontsize=14, fontweight='bold')
ax3.tick_params(axis='x', rotation=45)
ax3.grid(True, alpha=0.3)

# Bar'ların üzerine değerleri yaz
for bar, error, result in zip(bars, error_percentages, range_results):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
            f'{error:.1f}%\n(n={result["count"]})', ha='center', va='bottom', fontweight='bold')

# 4. R² Skorları
ax4 = axes[1, 1]
r2_scores = [result['r2'] for result in range_results]

bars2 = ax4.bar(range_labels, r2_scores, color=colors, alpha=0.7)
ax4.set_ylabel('R² Skoru', fontsize=12)
ax4.set_title('Fiyat Aralığına Göre R² Skorları', fontsize=14, fontweight='bold')
ax4.tick_params(axis='x', rotation=45)
ax4.grid(True, alpha=0.3)

# Bar'ların üzerine değerleri yaz
for bar, r2 in zip(bars2, r2_scores):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{r2:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# Genel performans metrikleri
overall_mae = mean_absolute_error(y_test_sample, predictions)
overall_rmse = np.sqrt(mean_squared_error(y_test_sample, predictions))
overall_r2 = r2_score(y_test_sample, predictions)
overall_error_pct = np.mean(np.abs(errors))

print(f"\n📈 GENEL PERFORMANS METRİKLERİ:")
print(f"• Ortalama Mutlak Hata (MAE): ${overall_mae:,.0f}")
print(f"• Kök Ortalama Kare Hata (RMSE): ${overall_rmse:,.0f}")
print(f"• R² Skoru: {overall_r2:.3f}")
print(f"• Ortalama Hata Yüzdesi: {overall_error_pct:.1f}%")

print(f"\n📊 FİYAT ARALIĞI DETAYLARI:")
for i, (label, result) in enumerate(zip(range_labels, range_results)):
    print(f"• {label}: Hata %{result['error_pct']:.1f}, R² {result['r2']:.3f}, Örnek {result['count']}")

# En iyi ve en kötü performans
best_range_idx = np.argmin(error_percentages)
worst_range_idx = np.argmax(error_percentages)

print(f"\n🏆 EN İYİ PERFORMANS: {range_labels[best_range_idx]} (Hata: %{error_percentages[best_range_idx]:.1f})")
print(f"⚠️  EN KÖTÜ PERFORMANS: {range_labels[worst_range_idx]} (Hata: %{error_percentages[worst_range_idx]:.1f})")

if overall_r2 > 0.8:
    print(f"\n🟢 Mükemmel performans!")
elif overall_r2 > 0.6:
    print(f"\n🟡 İyi performans")
elif overall_r2 > 0.4:
    print(f"\n🟠 Orta performans")
else:
    print(f"\n🔴 Düşük performans - model iyileştirilmeli")
