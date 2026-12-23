# Adım 8 – Genel rapor

**Dosyalar:** `RAPOR\genel_rapor.md`

## Ne yapıldı, neden, sonuçlar (süreç günlüğünden)

**Dosya:** `RAPOR\genel_rapor.md` (yeni)

#### Ne yapıldı?
Bütün model adımları (RF, SVM, k-NN, MLP ve karşılaştırma) tamamlandığı için projenin genel raporu yazıldı. Yeni bir model eğitilmedi, kod çalıştırılmadı. Rapordaki bütün sayılar bu günlükteki ve `adim5_sonuclar.json`, `adim6_sonuclar.json`, `adim7_sonuclar.json` dosyalarındaki gerçek çalıştırma sonuçlarından alındı.

#### Neden?
Proje planının son adımı rapordu. Burak'ın önceliğine uygun olarak rapor sayılardan çok yöntemlere ağırlık veriyor: sinyalin neden frekans ekseninde incelendiği, Welch'in nasıl çalıştığı, pencereleme, log10/StandardScaler/PCA'nın ne işe yaradığı, segment bazlı çapraz doğrulamanın neden şart olduğu ve dört modelin çalışma mantığı.

#### Raporun bölümleri
1. Problem (2/4/10 sınıflı üç soru) · 2. Veri seti (227 segment, 22.700 pencere) · 3. Ön işleme ve öznitelikler (Welch, 2050 öznitelik) · 4. Değerlendirme (StratifiedGroupKFold, metrikler) · 5. Modeller (mantık, parametreler, projedeki davranış) · 6. Karşılaştırma tabloları ve en iyi model · 7. Yöntem dersleri · 8. Hatalar/kısıtlar · 9. Sonuç · 10. Geliştirme önerileri.

#### Ana sonuç (rapordan)
- Drone var/yok: dört model de %99,5–99,9.
- Drone modeli: RF (%85,8) ve MLP (%85,7 / F1 %87,7) başa baş.
- Uçuş modu: en iyi **MLP, %77,7 doğruluk / %75,6 macro F1**. Genel seçim MLP, güçlü ikinci RF.

#### Sıradaki adım
Planlanan bütün adımlar bitti. Zamanlanmış görev kapatılabilir. İstenirse rapordaki geliştirme önerilerinden (ör. spektrogram + CNN, hiperparametre araması) biri yeni bir çalışma olarak ele alınabilir.
