# DroneRF Projesi – Yöntemler Rehberi

Bu rehber projede kullandığımız her yöntemi anlatıyor: ne yaptığını, nasıl çalıştığını, parametrelerinin ne işe yaradığını, neden seçildiğini ve bu projede nasıl davrandığını. Sayılar yalnızca projede gerçekten çalıştırılan koddan alındı. Sonuçların özeti ve karşılaştırması [`genel_rapor.md`](genel_rapor.md) dosyasında.

---

## 0. Büyük resim: ham sinyalden karara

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

---

## 1. Veri seti: DroneRF

- Veri seti, drone ile kumandası arasındaki 2,4 GHz Wi-Fi bandındaki haberleşmenin kaydedilmesiyle hazırlandı. Kayıt iki alıcıyla yapıldı: biri bandın **alt yarısını (L)**, diğeri **üst yarısını (H)** dinledi. Aynı anda alınan L ve H kayıtları bir **segment** oluşturuyor.
- Dosya adındaki **BUI kodu** etiketi taşıyor: `00000` arka plan (drone yok), `100xx` Bebop, `101xx` AR, `11000` Phantom. Son iki bit uçuş modunu gösteriyor: bağlı (açık ve kumandaya bağlı), asılı (havada sabit), uçuş, video kaydederek uçuş. Phantom'un tek modu var.
- Elimizdeki tablo **227 segment**, toplam **22.700 pencere**. Bunun 4100'ü arka plan, 2100'er pencere de diğer modlardan (AR-video'da 1800).
- Veri setinin yayınlandığı makaleye göre her segment yaklaşık 0,25 saniyelik kayıt ve alıcılar 40 MHz bant genişliğinde çalışıyor. Bu rehberdeki "fiziksel" hesaplar (süre, Hz çözünürlüğü) bu varsayıma dayanıyor. Kodda `fs=1` kullandık, yani frekans ekseni "örnekleme frekansının kesri" cinsinden.

---

## 2. Pencereleme (Adım 3)

**Ne yapar?** 10 milyonluk kaydı 100.000 örneklik ardışık dilimlere böler. Her kayıttan 100 pencere çıkar.

**Neden?**
- **Daha çok örnek:** 227 segment, makine öğrenmesi için çok az. 22.700 pencere ise yeterli.
- **Gerçekçilik:** Gerçek bir tespit sisteminde 0,25 sn bekleyemezsin, kısa bir dilimden karar vermen gerekir. 100.000 örnek, yukarıdaki varsayımla yaklaşık 2,5 ms ediyor.
- **Bedeli:** Aynı segmentten gelen pencereler birbirine çok benzer (aynı drone, aynı an, aynı ortam). Bu yüzden eğitim/test ayrımı **segment bazlı** yapılmak zorunda (bkz. Bölüm 6).

---

## 3. Welch güç spektral yoğunluğu (PSD) (Adım 2–3)

**Ne yapar?** Bir pencerenin gücünün frekanslara nasıl dağıldığını tahmin eder.

**Nasıl çalışır?**
1. 100.000 örneklik pencere 2048 örneklik **parçalara** bölünür. Parçalar **%50 üst üste biner** (her biri 1024 örnek kayar), böylece 96 parça çıkar.
2. Her parçanın ortalaması çıkarılır (`detrend="constant"`, yani DC bileşen atılır). Ardından parça bir **Hann penceresiyle** çarpılır: bu, kenarları yumuşakça sıfıra indiren çan biçimli bir eğri.
3. Her parçanın **FFT**'si alınır ve genliğin karesi hesaplanır (periodogram).
4. 96 periodogramın **ortalaması** alınır. Sonuç 2048/2 + 1 = **1025 frekans bini**.

**Parçaların görevleri:**
- **Ortalama alma:** Tek bir FFT'nin spektrumu çok gürültülüdür (her bin rastgele oynar). 96 tanesinin ortalaması bu oynamayı kabaca √96 ≈ 10 kat azaltır. Welch'in asıl kazancı bu: **daha düzgün, daha güvenilir spektrum.**
- **Hann penceresi:** Parçayı keskin biçimde kesmek, spektrumda olmayan frekansların "sızmasına" yol açar (spektral sızıntı). Hann bunu azaltır.
- **%50 örtüşme:** Hann kenarları bastırdığı için kenardaki bilgi kaybolur. Örtüşme o bilgiyi bir sonraki parçada geri kazandırır.
- **`nperseg=2048` (frekans çözünürlüğü ↔ gürültü dengesi):** Parça büyüdükçe frekans çözünürlüğü incelir ama ortalanacak parça sayısı azalır, spektrum gürültülenir. 2048 ile çözünürlük, 40 MHz varsayımıyla 40 MHz / 2048 ≈ 19,5 kHz. Wi-Fi kanal yapısını görmeye yeterli, 96 parçalık ortalama için de yeterince kısa.

**Neden ham sinyal yerine PSD?** RF sinyalinin fazı ve anlık değeri her an değişir. Oysa "hangi bantta ne kadar güç var" bilgisi drone ve moda göre **tutarlı** bir imza bırakır. PSD, modelin işini bu imzaya indirger.

**L + H birleştirme:** Her pencerenin L ve H spektrumları yan yana konarak 2050 sayılık tek bir öznitelik vektörü oluşur. Böylece model bütün 2,4 GHz bandını birlikte görür.

---

## 4. Logaritmik ölçek (log10) (Adım 4'ten itibaren)

**Ne yapar?** Her güç değerinin log10'unu alır. Bu, dB ölçeğinin 1/10'u gibi düşünülebilir. Tablomuzda değerler log10 sonrası 0,04 ile 8,55 arasında, yani ham güçte yaklaşık **8 mertebe** fark var.

**Neden?**
- Ham güçte birkaç dev tepe her şeye hükmeder. Zayıf ama ayırt edici bantlar (ör. video yayınının küçük bir yan bandı) görünmez kalır.
- Log, çarpımsal farkları toplamsal farklara çevirir. "Bu bant ötekinden 100 kat güçlü" bilgisi, "2 birim yüksek" bilgisine dönüşür. Mesafe kullanan modeller (SVM, k-NN) ve sinir ağları bu ölçekte çok daha sağlıklı çalışır.
- `+1e-12`, log(0) hatasını önlemek için eklenen çok küçük bir sayı.
- Random Forest aslında logdan etkilenmez: ağaçlar yalnızca "değer eşikten büyük mü?" diye sorar, log da sıralamayı değiştirmez. Yine de bütün modellerde aynı girişi kullanmak için log her yerde uygulandı.

---

## 5. Üç sınıflandırma problemi

Aynı öznitelik tablosuyla zorluğu giderek artan üç soru soruyoruz:

| Problem | Sınıf sayısı | Ne öğreniliyor? |
|---|---|---|
| Drone var mı? | 2 | Bantta drone haberleşmesi var mı, yok mu (tespit) |
| Drone modeli | 4 | Yok / Bebop / AR / Phantom (tanıma) |
| Uçuş modu | 10 | Modelin yanında drone'un ne yaptığı (davranış) |

Bu kurgu, hangi bilginin spektrumda ne kadar "kolay" saklandığını gösteriyor. Drone'un varlığı çok belirgin. Modelin kimliği orta zorlukta. Mod ise ince bir bilgi: aynı drone'un asılı ve uçuş halleri birbirine çok benziyor.

---

## 6. Değerlendirme yöntemi: segment bazlı çapraz doğrulama

### 6.1 Eğitim / test ayrımı neden var?
Model, eğitimde gördüğü verilerde her zaman iyidir. Asıl soru, **hiç görmediği** veride ne kadar iyi olduğu. Bu yüzden verinin bir kısmı test için saklanır.

### 6.2 k katlı çapraz doğrulama (k-fold CV)
Tek bir eğitim/test ayrımı şansa bağlı olabilir. Veriyi **5 parçaya (kat)** bölüyoruz. Her turda 4 katla eğitip kalan 1 katla test ediyoruz. 5 tur sonunda her pencere **tam bir kez** test edilmiş oluyor. Sonuç 5 turun ortalaması, "±" değeri de katlar arası standart sapma, yani sonucun ne kadar oynak olduğu.

### 6.3 Stratified (katmanlı)
Her katta sınıf oranları yaklaşık aynı tutulur. Böylece bir katta Phantom'un hiç olmadığı ya da çok fazla olduğu bir durum oluşmaz.

### 6.4 Group (grup bazlı): projenin en kritik kararı
`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`, her pencerenin hangi segmentten geldiğine (`grup`) bakar. **Bir segmentin 100 penceresinin hepsi aynı kata düşer.**

**Neden?** Aynı segmentin pencereleri aynı anın, aynı drone'un, aynı ortamın kayıtları, dolayısıyla birbirine benzer. Rastgele bölseydik, segmentin bazı pencereleri eğitimde bazıları testte olurdu. Model test penceresinin "ikizini" eğitimde görmüş olur ve kısmen **ezberden** skor alırdı. Buna **veri sızıntısı (data leakage)** denir. Sızıntılı skor, modelin yeni bir kayıtta, yani gerçek hayatta ne yapacağını abartır.

**Projede ölçtüğümüz (Adım 7):** Rastgele bölme, 10 sınıflı problemde RF'yi %75,8'den %77,5'e (+1,7 puan), k-NN'i %69,0'dan %72,2'ye (+3,2 puan) çıkardı. Fark beklenenden **küçük**: bu veri setinde bir segmentin kendi pencereleri, aynı sınıfın diğer segmentlerinden çok daha fazla birbirine benzemiyor. Bunun olası nedeni şu: aynı moddaki segmentler zaten aynı uçuş kaydının ardışık parçaları. Yani segment bazlı bölme bile "aynı oturum" benzerliğini tamamen ortadan kaldırmıyor olabilir. Gerçekten yeni bir uçuşta başarı biraz daha düşük çıkabilir. Bu da bir kısıt: oturum/uçuş bilgisi veri setinde olmadığı için bunu test edemiyoruz. Yine de doğru yöntem segment bazlı bölme. Sızıntının küçük olduğunu ancak ölçünce öğrendik.

**`random_state=0`:** Katlara dağıtımdaki rastgeleliği sabitler. Bütün modeller **aynı katlarla, aynı test pencereleriyle** değerlendiriliyor. Karşılaştırma ancak böyle adil olur.

### 6.5 Ön işleme de katın içinde öğrenilir (Pipeline)
Ölçekleme ve PCA da veriden bir şeyler "öğrenir" (ortalama, std, ana yönler). Bunlar bütün veride hesaplansaydı test verisinden bilgi sızardı. scikit-learn `Pipeline` sayesinde her katta **yalnızca eğitim kısmında** öğrenilip teste uygulanıyorlar.

---

## 7. Başarı ölçütleri

- **Accuracy (doğruluk):** Doğru tahmin / toplam tahmin. Anlaşılır bir ölçüt. Ama sınıflar dengesizse yanıltabilir: arka plan 4100 pencereyle en kalabalık sınıf, onu iyi bilen model accuracy'yi şişirebilir.
- **Precision (kesinlik):** "Phantom" dediklerimin ne kadarı gerçekten Phantom?
- **Recall (duyarlılık):** Gerçek Phantom'ların ne kadarını yakaladım?
- **F1:** Precision ile recall'un harmonik ortalaması. İkisinden biri düşükse F1 de düşük çıkar.
- **Macro F1:** Her sınıfın F1'i ayrı hesaplanır, sonra **sınıf büyüklüğüne bakmadan** ortalaması alınır. Küçük ve zor sınıflar da eşit söz hakkına sahip olur. Bu yüzden accuracy'nin yanında hep macro F1'e bakıyoruz.
- **Karışıklık matrisi (confusion matrix):** Satır gerçek sınıf, sütun tahmin edilen sınıf. Satır bazında normalize ettik, yani köşegen o sınıfın recall'u. Köşegen dışındaki hücreler **hangi sınıfın hangisiyle karıştırıldığını** gösterir. Tek bir sayının söyleyemediği hata yapısını gösterdiği için en öğretici çıktı bu.

---

## 8. Ön işleme yöntemleri (SVM, k-NN, MLP için)

### 8.1 StandardScaler (standartlaştırma)
**Ne yapar?** Her özniteliği `(x − ortalama) / std` dönüşümüyle ortalaması 0, standart sapması 1 olan bir öznitelik haline getirir.

**Neden?** SVM ve k-NN noktalar arası **mesafeye** bakar. Bir bandın değerleri 0–8 aralığında, diğerininki 0–0,5 aralığında oynasa mesafeyi tek başına ilki belirler. Ölçekleme bütün bantlara eşit söz hakkı verir. Sinir ağları da ölçekli girişle daha hızlı ve kararlı öğrenir. **RF'de gerekmez**: ağaç eşikleri ölçekten bağımsızdır.

### 8.2 PCA (Temel Bileşen Analizi)
**Ne yapar?** 2050 boyutlu veride **varyansın en büyük olduğu yönleri** bulur ve veriyi bu yönlere izdüşürür. Biz ilk 100 yönü (bileşeni) tuttuk, yani 2050 → 100.

**Nasıl çalışır?** Özniteliklerin kovaryans matrisinin özvektörleri hesaplanır. En büyük özdeğerlere sahip özvektörler en çok "yayılımın" olduğu yönlerdir.

**Neden kullandık (SVM ve k-NN'de)?**
- **Boyutun laneti:** Çok boyutlu uzayda bütün noktalar birbirine neredeyse eşit uzaklıkta olur. Bu, "en yakın komşu" kavramını anlamsızlaştırır. Boyutu düşürmek k-NN'e yardım eder.
- **Hız:** SVM ve k-NN mesafe hesaplarını 2050 yerine 100 boyutta yapar.
- Komşu frekans binleri birbirine çok benzediği için (çok yüksek korelasyon) özniteliklerin büyük kısmı tekrar eden bilgi taşıyor.

**Projede ne gördük?** Ölçeklenmiş verimizde **ilk 10 bileşen varyansın %98,9'unu**, ilk 100 bileşen %99,5'ini açıklıyor. Yani verideki değişimin neredeyse tamamı birkaç yönde, büyük ihtimalle toplam güç seviyesi gibi kaba farklarda. Bu da PCA'nın bir **sınırını** gösteriyor: PCA "en çok değişen" yönleri tutar, "sınıfları en iyi ayıran" yönleri değil. Modları ayıran ince spektral detaylar küçük varyanslı yönlerde kalmış olabilir. PCA kullanan SVM ve k-NN'in 10 sınıfta, PCA kullanmayan RF ve MLP'nin gerisinde kalmasının olası bir nedeni bu. (Bu bir yorum, ayrıca test edilmedi.)

---

## 9. Sınıflandırma modelleri

### 9.1 Random Forest (Rastgele Orman) – Adım 4

**Temel parça: karar ağacı.** Veriye bir dizi evet/hayır sorusu sorar: "L bandının 312. bininin gücü 4,1'den büyük mü?" Her düğümde, sınıfları en iyi ayıran soruyu seçer. Ölçüt **Gini safsızlığı**dır: bir düğümdeki sınıflar ne kadar karışıksa Gini o kadar yüksektir. Yaprağa gelindiğinde bir sınıf kararı verilir.
- Tek ağacın sorunu şu: eğitim verisini çok iyi ezberler ve yeni veride kararsızdır (yüksek varyans).

**Orman nasıl kurulur?**
1. **Bagging (bootstrap):** Her ağaç, eğitim verisinden **yerine koyarak** rastgele seçilmiş bir örneklemle eğitilir. Her ağaç verinin biraz farklı bir halini görür.
2. **Rastgele öznitelik alt kümesi:** Her düğümde 2050 özniteliğin hepsine değil, rastgele √2050 ≈ **45** tanesine bakılır (`max_features="sqrt"`, varsayılan). Bu ağaçları birbirinden farklılaştırır: hep aynı "en güçlü" bandı seçmezler.
3. **Oylama:** 100 ağacın her biri bir tahmin yapar, çoğunluk kazanır.

**Neden işe yarar?** Birbirinden bağımsız hatalar yapan çok sayıda ağacın ortalaması, tek ağaçtan çok daha kararlıdır. Ağaçlardan biri yanılsa bile diğerleri düzeltir.

**Parametreler:** `n_estimators=100` (ağaç sayısı: arttıkça sonuç kararlılaşır ama yavaşlar), `random_state=0` (tekrarlanabilirlik), `n_jobs=-1` (bütün işlemci çekirdeklerini kullan).

**Özellikleri:**
- ✅ Ölçekleme gerektirmez, 2050 öznitelikle doğrudan çalışır.
- ✅ Az ayarla iyi sonuç verir. İlk denenecek model olarak seçilmesinin nedeni bu.
- ✅ Hangi frekans binlerinin önemli olduğunu söyleyebilir (feature importance). Projede henüz kullanılmadı, iyi bir geliştirme fikri.
- ⚠️ Model dosyası büyük olabilir. Tahmin, 100 ağacın hepsinden geçmeyi gerektirir.

### 9.2 SVM (Destek Vektör Makinesi) – Adım 5

**Temel fikir:** İki sınıfı ayıran sınırlardan, iki sınıfa da **en uzak** olanı seçer (en geniş "güvenlik koridoru" = marj). Sınırı belirleyen, sınıra en yakın birkaç noktadır. Bunlara **destek vektörleri** denir, model aslında yalnızca bunları hatırlar.

**Çekirdek hilesi (kernel trick):** Veri düz bir çizgiyle (hiper-düzlemle) ayrılamıyorsa, SVM veriyi dolaylı olarak daha yüksek boyutlu bir uzaya taşır ve orada düz ayırır. Orijinal uzaya bakınca bu, eğri bir sınır olur. **RBF (Gauss) çekirdeği** iki nokta arasındaki benzerliği `exp(−γ·mesafe²)` ile ölçer: yakın noktalar benzer, uzak noktalar ilgisiz sayılır.

**Parametreler:**
- **`C=10`:** Hatalara ne kadar ceza verileceği. Büyük C, eğitim verisini daha sıkı ayırmaya çalışır (karmaşık sınır, ezber riski). Küçük C geniş marja razı olur ve birkaç hatayı tolere eder (basit sınır).
- **`gamma="scale"`:** Bir noktanın etki alanının ne kadar geniş olduğu. Büyük γ çok "kıvrımlı" sınırlar çizer, küçük γ yumuşak sınırlar. "scale" değeri bunu verinin varyansına göre otomatik seçer.
- **Çok sınıf:** SVM aslında iki sınıflıdır. 10 sınıf için scikit-learn her sınıf çifti için ayrı bir SVM eğitir (one-vs-one: 45 tane) ve oylatır.

**Özellikleri:**
- ✅ Matematiksel olarak sağlam, orta boyutlu verilerde çok güçlü.
- ⚠️ Ölçeklemeye çok duyarlı. C ve γ'ya da duyarlı: biz ayar araması (grid search) yapmadık, ilk deneme değerlerini kullandık.
- ⚠️ Eğitim süresi örnek sayısıyla hızla büyür (kabaca n² – n³). Büyük veride yavaşlar, PCA ile hızlandırdık.

### 9.3 k-NN (k En Yakın Komşu) – Adım 5

**Temel fikir:** "Bana arkadaşını söyle, sana kim olduğunu söyleyeyim." Yeni bir pencere geldiğinde eğitim verisinde ona **en yakın k=5 pencere** bulunur (Öklid mesafesiyle) ve çoğunluk hangi sınıftaysa tahmin o olur.

**"Eğitim" yok:** k-NN bütün eğitim verisini olduğu gibi saklar, öğrenme aşaması yoktur ("tembel öğrenme"). Bütün iş tahmin anında yapılır.

**Parametreler:**
- **`n_neighbors=5`:** k küçükse model gürültüye duyarlıdır (tek bir yanlış komşu kararı değiştirir). k büyükse sınırlar bulanıklaşır, küçük sınıflar yutulur.
- **Mesafe:** Öklid. Bu yüzden ölçekleme ve PCA burada **zorunlu** gibi.

**Özellikleri:**
- ✅ En basit ve en sezgisel yöntem. Parametresi az, eğitimi anında.
- ⚠️ Tahmin pahalıdır: her yeni pencere için bütün eğitim verisine mesafe hesaplanır.
- ⚠️ Yüksek boyutta zayıflar (boyutun laneti).
- ⚠️ **Sızıntıya en duyarlı model (teoride):** Test penceresinin "ikizi" eğitimdeyse k-NN onu doğrudan bulur ve doğru cevabı kopyalar. Adım 7'deki sızıntı deneyinde k-NN'i bu yüzden seçtik. Ölçünce gerçekten RF'den daha çok etkilendi (+3,2 puana karşı +1,7), ama fark beklediğimizden küçüktü (bkz. 6.4).

### 9.4 MLP (Çok Katmanlı Algılayıcı – basit sinir ağı) – Adım 6

**Yapı:** 2050 giriş → 256 nöron → 128 nöron → çıkış (sınıf sayısı kadar).
- Her **nöron**, bir önceki katmandaki bütün değerlerin **ağırlıklı toplamını** alır, bir sabit (bias) ekler ve sonucu bir **aktivasyon fonksiyonundan** geçirir.
- **ReLU** (`max(0, x)`): Negatifi sıfırlar, pozitifi geçirir. Ağa doğrusal olmama kazandırır. ReLU olmasaydı katmanlar ne kadar çok olursa olsun ağ tek bir doğrusal işlem gibi davranırdı.
- **Çıkış:** Çok sınıflı problemde **softmax** her sınıf için toplamı 1 olan olasılıklar üretir. 2 sınıflı problemde tek bir sigmoid çıkış kullanılır.
- Toplam öğrenilen parametre (10 sınıf için): 2050·256 + 256 + 256·128 + 128 + 128·10 + 10 = **559.242**.

**Nasıl öğrenir?**
1. **İleri geçiş:** Girişten çıkışa hesaplama yapılır, tahmin olasılıkları bulunur.
2. **Kayıp (loss):** Doğru sınıfa verilen olasılık ne kadar düşükse ceza o kadar büyük olur (çapraz entropi / log-loss).
3. **Geri yayılım (backpropagation):** Zincir kuralıyla her ağırlığın kayba katkısı (gradyan) hesaplanır.
4. **Adam optimizasyonu:** Ağırlıklar gradyanın tersi yönünde küçük adımlarla güncellenir. Adam her ağırlık için adım büyüklüğünü geçmiş gradyanlara bakarak kendisi ayarlar, düz gradyan inişinden daha hızlı ve kararlıdır.

**Parametreler ve görevleri:**
- **`hidden_layer_sizes=(256, 128)`:** Ağın kapasitesi. Daha büyük ağ daha karmaşık ilişkiler öğrenebilir ama daha çok veri ister ve ezberleme riski artar. ~18 bin eğitim penceresi ve 2 çekirdekli makine için "küçük ağ" seçtik.
- **`learning_rate_init=1e-3`:** Adım büyüklüğü. Büyükse ağ salınır ve ıraksar, küçükse çok yavaş öğrenir.
- **`batch_size=256`:** Ağırlıklar her 256 pencerede bir güncellenir (mini-batch). Bütün veriyi beklemekten hızlıdır. Bir parça gürültü içerdiği için yerel tuzaklardan kaçmaya da yardım eder.
- **`alpha=1e-3` (L2 düzenlileştirme):** Büyük ağırlıklara ceza verir. Ağ tek tek binlere aşırı güvenemez, daha genel kurallar öğrenir.
- **`early_stopping` (erken durdurma):** Eğitim verisinin %10'u kenara ayrılır. Her turdan (epoch) sonra bu kısımdaki başarıya bakılır. 10 tur üst üste iyileşme olmazsa eğitim durur. Ağın ezberlemeye başladığı noktada durmasını sağlar. Projede 2 sınıflı problemde 13–18 turda, 10 sınıflı problemde 58–74 turda durdu: zor problem daha uzun öğrenmeye ihtiyaç duydu.

**Özellikleri:**
- ✅ Öznitelikler arası karmaşık, doğrusal olmayan ilişkileri kendisi öğrenir. PCA gibi bir ön seçime ihtiyaç duymadı.
- ✅ Tahmin hızlıdır: birkaç matris çarpımı.
- ⚠️ Eğitimi en yavaş model. Ayarlanacak parametre çok. Sonuç başlangıç ağırlıklarına biraz bağlı (`random_state` ile sabitledik).
- ⚠️ "Kara kutu": neden o kararı verdiğini RF kadar kolay söyleyemez.

---

## 10. Yöntemlerin karşılaştırmalı özellikleri

| Özellik | RF | SVM | k-NN | MLP |
|---|---|---|---|---|
| Temel mantık | Çok ağacın oylaması | En geniş marjlı sınır | En yakın komşuların oylaması | Katmanlı ağırlıklı toplamlar + öğrenme |
| Ölçekleme gerekir mi? | Hayır | Evet (kritik) | Evet (kritik) | Evet |
| Bu projede PCA | Yok | 100 bileşen | 100 bileşen | Yok |
| Ana parametreler | Ağaç sayısı, max_features | C, γ, çekirdek | k, mesafe | Katman boyutu, öğrenme hızı, alpha |
| Eğitim maliyeti (teori) | Orta | Örnek sayısıyla hızla artar | Yok (veriyi saklar) | En yüksek |
| **Ölçülen eğitim süresi** (10 sınıf, kat başına, 2 çekirdek) | 35,5 sn | 12,4 sn | 2,8 sn (yalnızca ölçekleme + PCA) | 90,2 sn |
| **Ölçülen tahmin süresi** (pencere başına) | 0,029 ms | 0,868 ms | 0,088 ms | 0,023 ms |
| Yorumlanabilirlik | İyi (öznitelik önemi) | Düşük | Orta ("şu örneklere benziyor") | Düşük |
| Sızıntı deneyi (rastgele − segment bazlı, 10 sınıf) | +1,7 puan | ölçülmedi | +3,2 puan | ölçülmedi |

**Ölçümler teoriyle ne kadar uyuşuyor?**
- **MLP** eğitimde en yavaş, tahminde en hızlı model. Bütün maliyeti eğitimde ödüyor, sonrasında birkaç matris çarpımıyla karar veriyor. Gerçek zamanlı bir tespit cihazı için bu iyi bir özellik.
- **SVM** tahminde açık ara en yavaş model (MLP'den yaklaşık 40 kat). Her tahminde çok sayıda destek vektörüyle çekirdek hesabı yapıyor ve 45 ikili SVM'i oylatıyor.
- **k-NN** teoride tahminde pahalı, ama burada 100 boyuta indirilmiş ~18 bin eğitim penceresi küçük bir veri. Bu yüzden SVM'den hızlı çıktı. Eğitim verisi büyüdükçe bu süre doğrusal olarak artar.
- **RF** her iki tarafta da dengeli.

---

## 11. Bu projede yöntemler ne gösterdi? (Adım 4–7 özeti)

- **Hangi bilgi spektrumda ne kadar kolay saklı?** Drone var/yok sorusunu dört model de ~%99,5+ ile çözdü: drone haberleşmesi spektrumda çok belirgin bir iz bırakıyor. Modelin kimliği ~%80–86'da kaldı, uçuş modu ~%69–78'de. Mod bilgisi spektrumda ince bir fark.
- **Sınıf bazlı bakış (adim7_sinif_bazli_f1.png):** Bütün modellerde kolay sınıflar aynı: Yok (~1,00), AR-video (0,91–0,98), Bb-bağlı ve Phantom (~0,85–0,89). Zorluk Bebop ve AR'nin **asılı/uçuş/bağlı** modlarında (F1 ~0,44–0,69). Yani zorluk modelden değil **veriden** geliyor: bu modlarda drone'un yaydığı sinyal birbirine çok benziyor. Video modunun kolay olması da mantıklı, çünkü video yayını belirgin bir ek veri trafiği demek.
- **PCA'nın etkisi:** PCA kullanan SVM ve k-NN, zor sınıflarda (özellikle AR-bağlı: 0,44 ve 0,53) PCA kullanmayan RF ve MLP'nin (0,64 ve 0,60) gerisinde kaldı. Bölüm 8.2'deki yorumla uyumlu: modları ayıran ince detay, varyansı küçük yönlerde kalıyor olabilir.
- **MLP neden 10 sınıfta öne geçti?** 2050 binin hepsini görüp bantlar arası ilişkileri kendisi öğreniyor. RF de 2050 bini görüyor, ama her düğümde tek bir binin eşiğine bakıyor. MLP en büyük farkı Bb-video (0,67 vs ~0,58) ve AR-asılı (0,66 vs ≤0,56) sınıflarında açtı.
