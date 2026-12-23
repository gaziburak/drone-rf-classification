# Son – Dersler, kısıtlar, sonuç ve öneriler

### 7. Yöntemler hakkında ne öğrendik?

1. **Zorluk veriden geliyor, modelden değil.** Dört model de aynı sınıflarda iyi (Yok, AR-video, Bb-bağlı, Phantom), aynı sınıflarda zayıf (Bebop ve AR'nin bağlı/asılı/uçuş modları). Model değiştirmek zor sınıfları birkaç puan iyileştiriyor, ama büyük sıçrama yapmıyor. Bu modlarda drone'un RF davranışı benzer olduğu için 100.000 örneklik kısa tek bir pencerenin ortalama spektrumu farkı tam yakalayamıyor olabilir.
2. **Spektrumun "ne kadar değiştiği" ile "neyi ayırdığı" farklı şeyler.** Ölçeklenmiş verimizde ilk 10 PCA bileşeni varyansın %98,9'unu açıklıyor. PCA en çok değişen yönleri tutar, sınıfları en iyi ayıran yönleri değil. PCA kullanan SVM ve k-NN'in zor sınıflarda geride kalması bununla uyumlu (bu bir yorumdur, ayrıca test edilmedi).
3. **Her yöntemin maliyeti farklı yerde.** k-NN eğitimde hiçbir şey yapmaz ama tahminde bütün veriyle mesafe hesaplar. SVM tahminde çok sayıda destek vektörü ve 45 ikili model kullanır, bu yüzden en yavaş tahmin onun. MLP bütün maliyeti eğitimde öder, tahmin birkaç matris çarpımıdır. Gerçek zamanlı bir drone dedektörü için **MLP ve RF** uygundur.
4. **Değerlendirme biçimi sonucu değiştirir (sızıntı deneyi).** Pencereler rastgele bölününce skor yükseldi: RF %75,8 → %77,5 (+1,7 puan), k-NN %69,0 → %72,2 (+3,2 puan). Görülen fark beklenenden küçük, ama yön doğru. Ezber tabanlı k-NN'in daha çok etkilenmesi teoriyle uyumlu. Rastgele bölmede katlar arası std de yapay olarak küçülüyor (RF ±0,4'e karşı ±1,5). Bu yüzden projede bütün sonuçlar segment bazlı bölmeyle raporlandı.

### 8. Hatalar ve kısıtlar

- **Oturum/uçuş bilgisi yok:** Segment bazlı bölme, aynı kaydın pencerelerinin eğitim ve teste dağılmasını önlüyor. Ancak aynı moddaki segmentler muhtemelen aynı uçuş kaydının ardışık parçaları. Veri setinde "hangi uçuş / hangi gün" bilgisi olmadığı için **tamamen yeni bir uçuşta** başarının ne olacağı test edilemedi; gerçek başarı biraz daha düşük olabilir.
- **Tek ortam, tek cihaz örneği:** Her drone modelinden bir cihaz ve tek bir kayıt ortamı var. Başka bir ortamda (farklı Wi-Fi yoğunluğu, mesafe) başarı düşebilir.
- **Hiperparametre araması yapılmadı:** SVM (`C`, `gamma`), k-NN (`k`), PCA bileşen sayısı, MLP mimarisi ilk makul değerlerle kullanıldı. Amaç aynı koşullarda adil kıyastı; ayar yapılsa özellikle SVM ve k-NN iyileşebilir.
- **PCA etkisi ayrıca ölçülmedi:** SVM/k-NN'in PCA'sız veya farklı bileşen sayısıyla sonucu denenmedi.
- **MLP erken durdurma ayrımı pencere bazlı:** Her katın içindeki %10'luk doğrulama kısmı segment bazlı değil, rastgele ayrıldı. Bu sadece "ne zaman dursun" kararını etkiler, test katına dokunmaz; ama erken durdurmanın bazen erken devreye girmesine (drone var/yok'ta 13–18 tur) yol açmış olabilir.
- **Sızıntı deneyi kısmi:** Süre nedeniyle yalnızca RF ve k-NN için yapıldı.
- **Hesaplama kısıtları:** Eğitimler 2 çekirdekli bulut makinesinde yapıldı; PyTorch yoktu ve paket kurulamadığı için MLP scikit-learn `MLPClassifier` ile eğitildi. Bu boyutta bir ağ için yeterli olsa da daha büyük/derin ağlar denenmedi.
- **Adım 4'ün ilk hali sonuç dosyası yazmıyordu;** RF sonuçları Adım 7'de aynı kodla yeniden üretilip `adim7_sonuclar.json`'a kaydedildi (sayılar aynı çıktı).

### 9. Sonuç

- RF spektrumundan **drone varlığı neredeyse kusursuz** tespit edilebiliyor (%99,5–99,9, dört modelde de).
- **Drone modeli** %86 civarında doğrulukla ayırt edilebiliyor (RF ve MLP).
- **Uçuş modu** (10 sınıf) en zor problem; en iyi sonuç **MLP ile %77,7 doğruluk, %75,6 macro F1**. Hatalar ağırlıklı olarak Bebop ve AR'nin bağlı/asılı/uçuş modları arasında.
- Proje boyunca en önemli yöntem dersi: **doğru değerlendirme kurgusu** (segment bazlı çapraz doğrulama, aynı bölmeler, aynı ön işleme) modeller arası farkın gerçek olup olmadığını anlamak için modelin kendisi kadar önemli.

### 10. Geliştirme önerileri

1. **Zamansal bilgi eklemek:** Ardışık birkaç pencerenin spektrumunu birlikte vermek veya spektrogram (zaman–frekans görüntüsü) üzerinde küçük bir **CNN** (evrişimli sinir ağı) eğitmek. Asılı/uçuş farkı zaman içindeki değişimde saklı olabilir.
2. **Pencere uzunluğunu denemek:** 100.000 yerine 200.000–500.000 örnek; daha uzun dinleme daha kararlı spektrum verir (karşılığında daha geç karar).
3. **Pencere kararlarını birleştirmek:** Bir segmentteki birkaç pencerenin tahminini oylamak; gerçek sistemde "son 0,1 saniyede çoğunluk" gibi.
4. **Hiperparametre araması:** Segment bazlı bölmeyi koruyarak `GridSearchCV` / `RandomizedSearchCV` ile SVM `C`/`gamma`, k-NN `k`, MLP katman boyutları.
5. **PCA yerine/yanında denetimli boyut indirme:** LDA veya RF öznitelik önemlerine göre seçilmiş frekans binleri; ayrıca hangi frekans bantlarının önemli olduğunu göstermek raporu güçlendirir.
6. **Hiyerarşik sınıflandırma:** Önce drone var mı → sonra hangi drone → sonra o drone'a özel mod sınıflandırıcı. Her alt problem daha basit hale gelir.
7. **Gürültü ve mesafe dayanıklılığı:** Spektrumlara yapay gürültü ekleyerek (farklı SNR seviyeleri) modellerin ne kadar dayanıklı olduğunu ölçmek.
