# Başlangıç – Problem ve veri seti

### 1. Problem

Drone'lar kumandalarıyla ve görüntü aktarımı için radyo frekansı (RF) üzerinden haberleşir. Bu haberleşme ortamda bir "parmak izi" bırakır: hangi frekanslarda ne kadar güç olduğu, drone'un markasına/modeline ve o an ne yaptığına (bağlanıyor, havada asılı, uçuyor, video kaydediyor) göre değişir.

Projenin sorusu: **Yalnızca ortamdaki RF sinyalini dinleyerek** şu üç soruyu cevaplayabilir miyiz?

| Problem | Sınıflar | Sınıf sayısı |
|---|---|---|
| Drone var mı? | Yok / Var | 2 |
| Hangi drone? | Yok / Bebop / AR / Phantom | 4 |
| Hangi drone ve hangi modda? | Yok, Bebop×4 mod, AR×4 mod, Phantom | 10 |

Modlar: **bağlı** (kumandaya bağlanmış, motor kapalı), **asılı** (havada sabit duruyor), **uçuş** (video kaydı olmadan uçuyor), **video** (uçarken video kaydı/aktarımı).

Bu bir **gözetimli sınıflandırma** problemidir: elimizde etiketli örnekler var, model bu örneklerden "spektrum → sınıf" eşlemesini öğrenir.

### 2. Veri seti

**DroneRF** açık veri seti kullanıldı. 2,4 GHz ISM bandı iki alıcıyla kaydedilmiştir: biri bandın **alt yarısını (L)**, diğeri **üst yarısını (H)** dinler. Her kayıt bir **BUI kodu** ile adlandırılır (ör. `10111` = drone var, AR, video modu); etiketler bu koddan üretildi (`adim3_oznitelik.py`, `etiketler()` fonksiyonu).

- Kayıtlar "segment" denen parçalar halinde; her segment için bir L ve bir H dosyası var (`<BUI><L/H>_<no>.csv`).
- Projede L ve H'si tam olan **227 segment** kullanıldı.
- Her segment 100.000 örneklik pencerelere bölündükten sonra toplam **22.700 pencere** elde edildi.

Sınıf başına pencere sayısı:

| Sınıf | Pencere |
|---|---|
| Yok (arka plan) | 4.100 |
| Bebop – bağlı / asılı / uçuş / video | 2.100'er |
| AR – bağlı / asılı / uçuş / video | 2.100 / 2.100 / 2.100 / 1.800 |
| Phantom | 2.100 |

Dağılım dengeye yakın; yalnızca "Yok" iki kat fazla. Yine de dengesizliğin etkisini görmek için doğruluğun yanında **macro F1** de raporlandı (bkz. Bölüm 5).

## Yöntem anlatımı (yöntemler rehberinden)

### 0. Büyük resim: ham sinyalden karara

```
Ham RF kaydı (L ve H bandı, her biri 10 milyon örnek)
   │  1) Pencereleme: 100.000 örneklik dilimler
   ▼
Her pencere için Welch güç spektrumu (L: 1025 + H: 1025 = 2050 sayı)
   │  2) log10: güç değerlerini dB benzeri ölçeğe çek
   ▼
Öznitelik tablosu: 22.700 pencere × 2050 öznitelik  (+ etiket + segment adı)
   │  3) Segment bazlı 5 katlı çapraz doğrulama (eğitim / test ayrımı)
   ▼
Model: Random Forest | SVM | k-NN | MLP   (gerekirse ölçekleme + PCA)
   │  4) Test katında tahmin
   ▼
Değerlendirme: accuracy, macro F1, karışıklık matrisi
```

Akışın mantığı şu: Ham sinyal model için çok uzun ve gürültülü, doğrudan anlamlı değil. Drone'u ele veren şey, **hangi frekanslarda ne kadar güç yaydığı**. O yüzden sinyali frekans domenine taşıyıp her pencereyi bir "spektrum parmak izine" çeviriyoruz. Modeller de bu parmak izlerini sınıflandırmayı öğreniyor.

### 1. Veri seti: DroneRF

- Veri seti, drone ile kumandası arasındaki 2,4 GHz Wi-Fi bandındaki haberleşmenin kaydedilmesiyle hazırlandı. Kayıt iki alıcıyla yapıldı: biri bandın **alt yarısını (L)**, diğeri **üst yarısını (H)** dinledi. Aynı anda alınan L ve H kayıtları bir **segment** oluşturuyor.
- Dosya adındaki **BUI kodu** etiketi taşıyor: `00000` arka plan (drone yok), `100xx` Bebop, `101xx` AR, `11000` Phantom. Son iki bit uçuş modunu gösteriyor: bağlı (açık ve kumandaya bağlı), asılı (havada sabit), uçuş, video kaydederek uçuş. Phantom'un tek modu var.
- Elimizdeki tablo **227 segment**, toplam **22.700 pencere**. Bunun 4100'ü arka plan, 2100'er pencere de diğer modlardan (AR-video'da 1800).
- Veri setinin yayınlandığı makaleye göre her segment yaklaşık 0,25 saniyelik kayıt ve alıcılar 40 MHz bant genişliğinde çalışıyor. Bu rehberdeki "fiziksel" hesaplar (süre, Hz çözünürlüğü) bu varsayıma dayanıyor. Kodda `fs=1` kullandık, yani frekans ekseni "örnekleme frekansının kesri" cinsinden.

### 5. Üç sınıflandırma problemi

Aynı öznitelik tablosuyla zorluğu giderek artan üç soru soruyoruz:

| Problem | Sınıf sayısı | Ne öğreniliyor? |
|---|---|---|
| Drone var mı? | 2 | Bantta drone haberleşmesi var mı, yok mu (tespit) |
| Drone modeli | 4 | Yok / Bebop / AR / Phantom (tanıma) |
| Uçuş modu | 10 | Modelin yanında drone'un ne yaptığı (davranış) |

Bu kurgu, hangi bilginin spektrumda ne kadar "kolay" saklandığını gösteriyor. Drone'un varlığı çok belirgin. Modelin kimliği orta zorlukta. Mod ise ince bir bilgi: aynı drone'un asılı ve uçuş halleri birbirine çok benziyor.
