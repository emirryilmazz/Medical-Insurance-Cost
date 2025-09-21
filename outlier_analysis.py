# Notebook'unuzda çalıştırmak için bu kodu kopyalayın
# Yeni bir cell oluşturun ve bu kodu yapıştırın

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Pipeline'ı yükle
print("🔍 Pipeline yükleniyor...")
pipeline = joblib.load("model/pipe.pkl")
print("✅ Pipeline başarıyla yüklendi")

# Test verisi boyutunu ayarla
NUM_SAMPLES = 4000  # Bu sayıyı değiştirebilirsiniz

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
if 'city_grouped' not in X_test_sample.columns:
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

X_test_pipeline = X_test_sample[pipeline_columns].copy()

# waterfront'ı int'e çevir
if X_test_pipeline['waterfront'].dtype == bool:
    X_test_pipeline['waterfront'] = X_test_pipeline['waterfront'].astype(int)

print(f"✅ Test verisi hazırlandı: {X_test_pipeline.shape}")

# Tahminler yap
print(f"🤖 {NUM_SAMPLES} tahmin yapılıyor...")
predictions = pipeline.predict(X_test_pipeline)
print(f"✅ Tahminler tamamlandı")

# Hata analizi
errors = predictions - y_test_sample
error_percentages = np.abs(errors) / y_test_sample * 100

print(f"\n📊 UÇ DEĞER ANALİZİ:")
print(f"=" * 50)

# Farklı hata eşikleri
thresholds = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
outlier_counts = []
outlier_percentages = []

for threshold in thresholds:
    count = np.sum(error_percentages > threshold)
    percentage = (count / len(error_percentages)) * 100
    outlier_counts.append(count)
    outlier_percentages.append(percentage)
    
    print(f"• %{threshold:2d}'den fazla hata: {count:4d} örnek ({percentage:5.1f}%)")

# En büyük hatalar
print(f"\n🔍 EN BÜYÜK HATALAR (İlk 10):")
max_error_indices = np.argsort(error_percentages)[-10:][::-1]

for i, idx in enumerate(max_error_indices):
    real = y_test_sample[idx]
    pred = predictions[idx]
    error_pct = error_percentages[idx]
    print(f"{i+1:2d}. Gerçek: ${real:8,.0f} | Tahmin: ${pred:8,.0f} | Hata: %{error_pct:6.1f}")

# En büyük ve en düşük tahminler
print(f"\n💰 EN BÜYÜK VE EN DÜŞÜK TAHMİNLER:")
print(f"=" * 50)

# En büyük tahminler
max_pred_indices = np.argsort(predictions)[-5:][::-1]
print(f"📈 EN BÜYÜK TAHMİNLER (İlk 5):")
for i, idx in enumerate(max_pred_indices):
    real = y_test_sample[idx]
    pred = predictions[idx]
    error_pct = error_percentages[idx]
    print(f"{i+1}. Gerçek: ${real:8,.0f} | Tahmin: ${pred:8,.0f} | Hata: %{error_pct:6.1f}")

print()

# En düşük tahminler
min_pred_indices = np.argsort(predictions)[:5]
print(f"📉 EN DÜŞÜK TAHMİNLER (İlk 5):")
for i, idx in enumerate(min_pred_indices):
    real = y_test_sample[idx]
    pred = predictions[idx]
    error_pct = error_percentages[idx]
    print(f"{i+1}. Gerçek: ${real:8,.0f} | Tahmin: ${pred:8,.0f} | Hata: %{error_pct:6.1f}")

# En büyük ve en düşük gerçek fiyatlar
print(f"\n🏠 EN BÜYÜK VE EN DÜŞÜK GERÇEK FİYATLAR:")
print(f"=" * 50)

# En büyük gerçek fiyatlar
max_real_indices = np.argsort(y_test_sample)[-5:][::-1]
print(f"📈 EN BÜYÜK GERÇEK FİYATLAR (İlk 5):")
for i, idx in enumerate(max_real_indices):
    real = y_test_sample[idx]
    pred = predictions[idx]
    error_pct = error_percentages[idx]
    print(f"{i+1}. Gerçek: ${real:8,.0f} | Tahmin: ${pred:8,.0f} | Hata: %{error_pct:6.1f}")

print()

# En düşük gerçek fiyatlar
min_real_indices = np.argsort(y_test_sample)[:5]
print(f"📉 EN DÜŞÜK GERÇEK FİYATLAR (İlk 5):")
for i, idx in enumerate(min_real_indices):
    real = y_test_sample[idx]
    pred = predictions[idx]
    error_pct = error_percentages[idx]
    print(f"{i+1}. Gerçek: ${real:8,.0f} | Tahmin: ${pred:8,.0f} | Hata: %{error_pct:6.1f}")

# Tahmin aralığı istatistikleri
print(f"\n📊 TAHMİN ARALIĞI İSTATİSTİKLERİ:")
print(f"=" * 50)
print(f"• En yüksek tahmin: ${np.max(predictions):,.0f}")
print(f"• En düşük tahmin: ${np.min(predictions):,.0f}")
print(f"• Tahmin aralığı: ${np.max(predictions) - np.min(predictions):,.0f}")
print(f"• Tahmin ortalaması: ${np.mean(predictions):,.0f}")
print(f"• Tahmin medyanı: ${np.median(predictions):,.0f}")

print(f"\n🏠 GERÇEK FİYAT ARALIĞI İSTATİSTİKLERİ:")
print(f"=" * 50)
print(f"• En yüksek gerçek fiyat: ${np.max(y_test_sample):,.0f}")
print(f"• En düşük gerçek fiyat: ${np.min(y_test_sample):,.0f}")
print(f"• Gerçek fiyat aralığı: ${np.max(y_test_sample) - np.min(y_test_sample):,.0f}")
print(f"• Gerçek fiyat ortalaması: ${np.mean(y_test_sample):,.0f}")
print(f"• Gerçek fiyat medyanı: ${np.median(y_test_sample):,.0f}")

# Fiyat aralığına göre uç değer analizi
def analyze_outliers_by_price_range(real_prices, predicted_prices, error_percentages, threshold=50):
    """Fiyat aralığına göre uç değer analizi"""
    
    # Fiyat aralıklarını oluştur
    price_ranges = [
        (0, 300000, "0-300K"),
        (300000, 500000, "300K-500K"),
        (500000, 750000, "500K-750K"),
        (750000, 1000000, "750K-1M"),
        (1000000, 1500000, "1M-1.5M"),
        (1500000, float('inf'), "1.5M+")
    ]
    
    range_results = []
    
    for low, high, label in price_ranges:
        mask = (real_prices >= low) & (real_prices < high)
        
        if np.sum(mask) > 0:
            range_errors = error_percentages[mask]
            outliers = np.sum(range_errors > threshold)
            total = len(range_errors)
            outlier_pct = (outliers / total) * 100
            
            range_results.append({
                'label': label,
                'total': total,
                'outliers': outliers,
                'outlier_pct': outlier_pct,
                'avg_error': np.mean(range_errors),
                'max_error': np.max(range_errors)
            })
    
    return range_results

# Fiyat aralığına göre analiz
range_results = analyze_outliers_by_price_range(y_test_sample, predictions, error_percentages, threshold=50)

print(f"\n📈 FİYAT ARALIĞINA GÖRE UÇ DEĞER ANALİZİ (%50+ hata):")
print(f"{'Aralık':<12} {'Toplam':<8} {'Uç Değer':<10} {'%':<8} {'Ort. Hata':<10} {'Max Hata':<10}")
print("-" * 70)

for result in range_results:
    print(f"{result['label']:<12} {result['total']:<8} {result['outliers']:<10} "
          f"{result['outlier_pct']:<7.1f}% {result['avg_error']:<9.1f}% {result['max_error']:<9.1f}%")

# Görselleştirme
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle(f'🚨 Uç Değer Analizi ({NUM_SAMPLES} test örneği)', fontsize=16, fontweight='bold')

# 1. Hata Yüzdesi Dağılımı
ax1 = axes[0, 0]
ax1.hist(error_percentages, bins=50, alpha=0.7, color='#FF6B6B', edgecolor='black')
ax1.axvline(50, color='red', linestyle='--', linewidth=2, label='%50 Eşik')
ax1.axvline(100, color='orange', linestyle='--', linewidth=2, label='%100 Eşik')
ax1.set_xlabel('Hata Yüzdesi (%)', fontsize=12)
ax1.set_ylabel('Frekans', fontsize=12)
ax1.set_title('Hata Yüzdesi Dağılımı', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Eşik Değerlerine Göre Uç Değer Sayıları
ax2 = axes[0, 1]
bars = ax2.bar([f'%{t}' for t in thresholds], outlier_counts, color='#4ECDC4', alpha=0.7)
ax2.set_xlabel('Hata Eşiği', fontsize=12)
ax2.set_ylabel('Uç Değer Sayısı', fontsize=12)
ax2.set_title('Eşik Değerlerine Göre Uç Değer Sayıları', fontsize=14, fontweight='bold')
ax2.tick_params(axis='x', rotation=45)
ax2.grid(True, alpha=0.3)

# Bar'ların üzerine değerleri yaz
for bar, count, pct in zip(bars, outlier_counts, outlier_percentages):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 5,
            f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontweight='bold')

# 3. Fiyat Aralığına Göre Uç Değer Yüzdesi
ax3 = axes[1, 0]
labels = [r['label'] for r in range_results]
outlier_pcts = [r['outlier_pct'] for r in range_results]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3'][:len(labels)]

bars3 = ax3.bar(labels, outlier_pcts, color=colors, alpha=0.7)
ax3.set_ylabel('Uç Değer Yüzdesi (%)', fontsize=12)
ax3.set_title('Fiyat Aralığına Göre Uç Değer Yüzdesi', fontsize=14, fontweight='bold')
ax3.tick_params(axis='x', rotation=45)
ax3.grid(True, alpha=0.3)

# Bar'ların üzerine değerleri yaz
for bar, pct, result in zip(bars3, outlier_pcts, range_results):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
            f'{pct:.1f}%\n(n={result["total"]})', ha='center', va='bottom', fontweight='bold')

# 4. Scatter Plot - Uç Değerler Vurgulanmış
ax4 = axes[1, 1]
# Normal hatalar
normal_mask = error_percentages <= 50
ax4.scatter(y_test_sample[normal_mask], predictions[normal_mask], 
           alpha=0.6, s=20, c='lightblue', label='Normal (≤%50 hata)')

# Uç değerler
outlier_mask = error_percentages > 50
ax4.scatter(y_test_sample[outlier_mask], predictions[outlier_mask], 
           alpha=0.8, s=30, c='red', label='Uç Değer (>%50 hata)')

# Mükemmel tahmin çizgisi
min_price = min(min(y_test_sample), min(predictions))
max_price = max(max(y_test_sample), max(predictions))
ax4.plot([min_price, max_price], [min_price, max_price], 'k--', alpha=0.8, linewidth=2, label='Mükemmel Tahmin')

ax4.set_xlabel('Gerçek Fiyat ($)', fontsize=12)
ax4.set_ylabel('Tahmin Edilen Fiyat ($)', fontsize=12)
ax4.set_title('Uç Değerler Vurgulanmış Scatter Plot', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Özet istatistikler
print(f"\n📊 ÖZET İSTATİSTİKLER:")
print(f"• Toplam test örneği: {NUM_SAMPLES}")
print(f"• %50'den fazla hata: {np.sum(error_percentages > 50)} örnek ({(np.sum(error_percentages > 50)/NUM_SAMPLES)*100:.1f}%)")
print(f"• %100'den fazla hata: {np.sum(error_percentages > 100)} örnek ({(np.sum(error_percentages > 100)/NUM_SAMPLES)*100:.1f}%)")
print(f"• Ortalama hata: {np.mean(error_percentages):.1f}%")
print(f"• Medyan hata: {np.median(error_percentages):.1f}%")
print(f"• En yüksek hata: {np.max(error_percentages):.1f}%")

# En problemli fiyat aralığı
worst_range = max(range_results, key=lambda x: x['outlier_pct'])
print(f"\n⚠️  EN PROBLEMLİ ARALIK: {worst_range['label']} (%{worst_range['outlier_pct']:.1f} uç değer)")

# En iyi fiyat aralığı
best_range = min(range_results, key=lambda x: x['outlier_pct'])
print(f"✅ EN İYİ ARALIK: {best_range['label']} (%{best_range['outlier_pct']:.1f} uç değer)")

print(f"\n🎯 SONUÇ: {NUM_SAMPLES} test örneğinden {np.sum(error_percentages > 50)} tanesi (%{(np.sum(error_percentages > 50)/NUM_SAMPLES)*100:.1f}) %50'den fazla hata içeriyor.")
