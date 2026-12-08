# Türkçe Haber Sınıflandırma — DistilBERT Fine-Tuning

> **Veri Seti:** `batubayk/TR-News` (~274K haber)  
> **Model:** `dbmdz/distilbert-base-turkish-cased` (68M parametre)  
> **Görev:** Haber metinlerini 10 ana kategoriye sınıflandırma  
> **Donanım:** RTX 4070 Laptop 8 GB VRAM  

---

## İçindekiler

1. [Proje Özeti](#1-proje-özeti)
2. [Mimari ve Eğitim Kararları](#2-mimari-ve-eğitim-kararları)
3. [Elde Edilen Sonuçlar](#3-elde-edilen-sonuçlar)
4. [Tespit Edilen Kısıtlayıcı Faktörler](#4-tespit-edilen-kısıtlayıcı-faktörler)
5. [ODTÜ Çalışmasıyla İlişki — Akademik Doğrulama](#5-odtü-çalışmasıyla-ilişki--akademik-doğrulama)
6. [Örtüşme Haritası: Proje Bulguları ↔ ODTÜ Bulguları](#6-örtüşme-haritası-proje-bulguları--odtü-bulguları)
7. [Sonuç ve Tartışma](#7-sonuç-ve-tartışma)
8. [Referanslar](#8-referanslar)

---

## 1. Proje Özeti

Bu proje, Türkçe haber metinlerinin otomatik olarak 10 tematik kategoriye sınıflandırılmasını hedeflemektedir. Ham veri setinde 122'den fazla alt-topic etiketi bulunmaktadır; bunlar anlamsal yakınlıkları temelinde 10 üst kategoriye haritalanmıştır: Gündem, Dünya, Spor, Ekonomi, Yaşam, Sağlık, Kültür-Sanat, Teknoloji, Eğitim ve Otomobil.

Model girdisi olarak yalnızca `title + abstract` alanları birleştirilmiş, `content` (haber gövdesi) kullanılmamıştır. Eğitim süreci 4 epoch sürmüş ve label smoothing, WeightedRandomSampler, mixed-precision (AMP) gibi teknikler uygulanmıştır.

Projenin eğitim, değerlendirme ve hata analizi aşamalarının tamamı `train_v3_1.ipynb` notebook'unda yer almaktadır.

---

## 2. Mimari ve Eğitim Kararları

**Tokenizer ve Model:** Türkçe'ye özel eğitilmiş `dbmdz/distilbert-base-turkish-cased`, 6 katmanlı DistilBERT mimarisi üzerine sınıflandırma başlığı eklenmiştir.

**Metin Temsili:** `MAX_LEN=256` token; ancak test setinde hiçbir metin bu sınırı aşmamaktadır — ortalama uzunluk 45 token, yani DistilBERT kapasitesinin yalnızca %17'si kullanılmaktadır.

**Dengesizlik Yönetimi:** 83.8:1 oranındaki sınıf dengesizliği (Gündem:Otomobil) için `WeightedRandomSampler` kullanılmıştır. Shannon Entropy değeri 0.763 olup ideal dengeli dağılımın (1.0) oldukça altındadır.

**Kayıp Fonksiyonu:** `LabelSmoothingCrossEntropy` ile regularizasyon sağlanmıştır.

**Optimizasyon:** AdamW optimizer, lineer warmup scheduler, gradient accumulation ve mixed-precision eğitim uygulanmıştır.

---

## 3. Elde Edilen Sonuçlar

| Epoch | Train Loss | Val Loss | Val Accuracy | Val F1 (macro) | Val Precision | Val Recall |
|-------|-----------|----------|-------------|----------------|--------------|------------|
| 1     | 0.8225    | 0.8289   | 0.7978      | 0.7498         | 0.6879       | 0.8596     |
| 2     | 0.5314    | 0.8068   | 0.8094      | 0.7683         | 0.7093       | 0.8649     |
| 3     | 0.4811    | 0.7527   | 0.8261      | 0.7847         | 0.7332       | 0.8602     |
| 4     | 0.4587    | 0.7458   | 0.8297      | 0.7886         | 0.7387       | 0.8615     |

Toplam test hata sayısı: 2,470 — bu hataların %60.9'u (1,505 örnek) gerçek etiketi "Gündem" olan örneklerden kaynaklanmaktadır.

---

## 4. Tespit Edilen Kısıtlayıcı Faktörler

Projenin derinlemesine hata analizi sonucunda, performans tavanını belirleyen faktörler aşağıdaki hiyerarşide sıralanmıştır:

| Sıra | Faktör | Tahmini Etki | Kanıt |
|------|--------|-------------|-------|
| 1 | Gündem'in taksonomik belirsizliği | ~%40 | Hataların %61'i Gündem kökenli; 19 farklı alt-topic |
| 2 | 83.8:1 sınıf dengesizliği | ~%20 | Shannon entropy 0.763 |
| 3 | Yaşam/Kültür-Sanat tanım zayıflığı | ~%15 | Yaşam precision 0.531; 26 heterojen alt-topic |
| 4 | Precision/recall asimetrisi | ~%10 | 4 epoch boyunca recall sabit ~0.86 |
| 5 | Yetersiz metin girişi | ~%10 | Ortalama 45 token; content alanı kullanılmıyor |
| 6 | Model kapasitesi | ~%5 | 68M parametre bu veri boyutu için yeterli |

**Temel bulgu:** Performans tavanı model mimarisi veya hiperparametreler tarafından değil, sınıflandırma taksonomisinin kendisi tarafından belirlenmektedir. Mevcut 10-sınıflı şema altında ~%85-87 accuracy ve ~%82-84 F1-macro teorik üst sınır olarak kabul edilebilir.

---

## 5. ODTÜ Çalışmasıyla İlişki — Akademik Doğrulama

### 5.1. Referans Çalışma

**"Evaluating the Quality of Benchmark Datasets for Low-Resource Languages: A Case Study on Turkish"**  
Cengiz, A. A., Sever, A. K., Ümütlü, E. E., Erdem, N. Ş., Aytan, B., Tufan, B., Topraksoy, A., Darıcı, E., & Toraman, Ç. (2025).  
*Proceedings of the Fourth Workshop on Generation, Evaluation and Metrics (GEM²), ACL 2025*, sayfa 471–487.

### 5.2. Çalışmanın Özeti

ODTÜ Bilgisayar Mühendisliği'nden Çağrı Toraman ve çok disiplinli ekibi (Bilkent, Turkcell AI, Hacettepe Sosyoloji, İstanbul Üniversitesi Dilbilim, ODTÜ Türk Dili), yaygın kullanılan 17 Türkçe benchmark veri setini altı sistematik kriter üzerinden değerlendirmiştir. 31 anotasyoncü tarafından gerçekleştirilen insan değerlendirmesine ek olarak, üç farklı LLM (GPT-4o, Llama-3.3-70B, Gemma-2-27B) de yargıcı olarak kullanılmıştır.

Değerlendirme kriterleri şunlardır: (1) Cevap doğruluğu, (2) Dilbilgisel doğruluk, (3) Bağdaşıklık ve tutarlılık, (4) Anlaşılabilirlik, akıcılık ve belirsizlik, (5) Teknik terim kullanımı, (6) Kültürel sağduyu bilgisiyle uyum.

### 5.3. Temel Bulgular

Çalışmanın ulaştığı sonuçlar şöyle özetlenebilir:

İncelenen 17 veri setinin %70'i, araştırmacıların belirlediği sezgisel kalite eşiğini (tüm kriterlerde ≥%90 doğruluk) karşılayamamıştır. Altı kriterin %85'i bu veri setleri tarafından sağlanamamaktadır. Yalnızca 5 veri seti (MMLU-Pro-TR, TR-PLU Next Event Prediction, TR-PLU Step Inference, WikiANN ve XCOPA) tüm kriterleri başarıyla geçmiştir.

LLM yargıcların insan anotasyoncülerle örtüşme oranı, özellikle kültürel sağduyu ve akıcılık kriterlerinde %80'in altında kalmıştır. Bu durum, otomatik etiketleme ya da çeviriye dayalı veri setlerinin kalite sorunlarını doğrudan işaret etmektedir.

---

## 6. Örtüşme Haritası: Proje Bulguları ↔ ODTÜ Bulguları

Aşağıda, bu projedeki deneysel gözlemler ile ODTÜ çalışmasının akademik bulguları arasındaki doğrudan karşılıklık noktaları haritalanmıştır. Her örtüşme noktası, projedeki somut kanıta ve makaledeki karşılık gelen argümana referans vermektedir.

---

### 6.1. Taksonomik Belirsizlik ↔ Cevap Doğruluğu Krizi

**Projedeki gözlem:** "Gündem" kategorisi, 19 farklı ham etiketten (Türkiye, siyaset, H. Bunu Konuşuyor, 2019 Yerel Seçim, Kadına Şiddet vb.) birleştirilmiş bir meta-kategoridir. Tek başına "Türkiye" etiketi egitim verisinin %32.7'sini oluşturmakta ve ekonomi politikasından magazin haberlerine kadar her şeyi kapsamaktadır. Hata analizinde modelin tahmini doğru olmasına rağmen etiketin yanlış olduğu çok sayıda örnek tespit edilmiştir:

- "Osmangazi Köprüsü'nde indirim yoğunluğu" → Gündem etiketi, model Ekonomi diyor (doğru)
- "HTC Haziran'da dibe vurdu" → Gündem etiketi, model Teknoloji diyor (doğru)
- "Hürrem kefende! Muhteşem Yüzyıl'da yer yerinden oynayacak" → Gündem etiketi, model Kültür-Sanat diyor (doğru)

**ODTÜ karşılığı:** Makalenin "Answer Correctness" kriteri, veri setindeki "altın standart" cevabın gerçekten doğru olup olmadığını değerlendirmektedir. Araştırmacılar, özellikle çeviriye dayalı veri setlerinde, çeviri hataları veya veri işleme kaynaklı bilgi kaybının cevap doğruluğunu sistematik olarak bozduğunu göstermişlerdir.

**Bağlantı:** Projedeki sorun çeviriden değil, kaynak haberlerin orijinal kategori etiketlerinden kaynaklanmaktadır. Ancak etkisi aynıdır — "gold label" güvenilir değildir. ODTÜ'nün XTREME-POS veri setinde tespit ettiği düşük cevap doğruluğu, bu projedeki Gündem etiketlerinin sistematik hatalılığıyla yapısal olarak özdeştir. Her iki durumda da raporlanan metrikler, modelin gerçek kapasitesini değil etiket gürültüsünün etkisini ölçmektedir.

---

### 6.2. Kültürel ve Bağlamsal Uyumsuzluk ↔ Artık Kategori Sorunu

**Projedeki gözlem:** "Yaşam" kategorisi (F1=0.611, precision=0.531), 26 farklı alt-topic'ten oluşmaktadır: genel yaşam, iş-yaşam, seyahat, merak edilenler, çevre, astroloji ve daha fazlası. Bu, anlamsal bir kategori olmaktan çok, başka hiçbir yere sığmayan haberlerin toplandığı bir artık kavram (residual category) işlevi görmektedir. Benzer şekilde, Gündem de 19 alt-topic ile aynı yapısal sorunu daha büyük ölçekte taşımaktadır.

**ODTÜ karşılığı:** Makalenin en özgün katkılarından biri, "Compliance with Cultural Common Sense Knowledge" kriterinin tanımlanmasıdır. Araştırmacılar, veri setlerinin Türkiye'nin toplumsal, ekonomik, kültürel ve coğrafi normlarıyla uyumlu olup olmadığını sosyologlar aracılığıyla değerlendirmiştir. Bulgular, LLM yargıçların kültürel sağduyu değerlendirmesinde insan anotasyoncülerle en düşük örtüşme oranlarına sahip olduğunu göstermektedir.

**Bağlantı:** Türk medyasında "Yaşam" ve "Gündem" kavramları, evrensel değil kültürel olarak belirlenmiş kategorizasyonlardır. Bir Türk editörün "yaşam" sayfasına koyduğu astroloji ile seyahat yazısı, Türk medya pratiğinde tutarlı görünür ancak bir makine öğrenmesi modeli için bu kategorinin öğrenilebilir bir karar sınırı yoktur. ODTÜ'nün kültürel sağduyu kriteri, tam olarak bu tür kültüre bağlı ama formal olarak tanımsız kategorilerin veri setlerinde yarattığı sorunları hedef almaktadır. Bu proje, o sorunun eğitim pipeline'ında nasıl somutlaştığının canlı bir örneğidir.

---

### 6.3. Çeviriye Dayalı Kalite Erozyonu ↔ Etiket Mirası Sorunu

**Projedeki gözlem:** Veri seti doğrudan Türkçe haber kaynaklarından derlenmiştir, ancak etiketler haber sitelerinin kendi editoryal kategorizasyonundan miras alınmıştır. Her site farklı bir taksonomi kullanmaktadır: bir kaynakta "Türkiye", diğerinde "turkiye" (küçük harf), bir üçüncüsünde "Gündem" olarak etiketlenen haberler aslında aynı içerik havuzundan gelmektedir. Bu etiket mirası, çeviri kaynaklı değildir ama çevirinin yarattığı sorunlarla aynı etkiyi üretmektedir — etiketler arası tutarsızlık ve semantik kayıp.

**ODTÜ karşılığı:** Makalenin temel motivasyonu, İngilizceden çevrilmiş veya çokdilli kaynaklardan uyarlanmış veri setlerinin dilsel ve kültürel uygunluk sorunları taşıdığıdır. Araştırmacılar, bu tür veri setlerinin "kalite ve uygunluğunun spesifik görevler için yeterince incelenmediğini" vurgulamaktadır.

**Bağlantı:** ODTÜ çalışması çeviriye dayalı veri setlerini hedef almıştır; bu projede ise sorun çeviriden değil, kaynak heterojenliğinden kaynaklanmaktadır. Ancak her iki durum da aynı kök sorunu paylaşmaktadır: veri setinin taksonomisi, görevin gerektirdiği anlamsal tutarlılığı taşımamaktadır. ODTÜ'nün STSb-TR'de makine çevirisinin yarattığı sorunlarla, bu projedeki editöryal etiket tutarsızlığının yapısal eşdeğerliği, düşük kaynaklı dillerde veri kalitesi probleminin tek bir kaynakla (çeviri veya etiketleme) sınırlı olmadığını göstermektedir.

---

### 6.4. LLM Yargıçların Yetersizliği ↔ Otomatik Etiketlemenin Sınırları

**Projedeki gözlem:** Hata matrisinde belirgin bir asimetrik akış gözlemlenmiştir — model Gündem örneklerini diğer 9 kategoriye aktif olarak dağıtmakta, ancak tersi minimum düzeydedir (Gündem precision = 0.964). Bu, modelin "Gündem" demeye son derece isteksiz olduğunu, WeightedRandomSampler'ın azınlık sınıflarına aşırı tahmin yüklediğini göstermektedir. En çok hata yapılan tahmin kategorileri: Yaşam (628, %25.4), Ekonomi (368, %14.9), Kültür-Sanat (331, %13.4).

**ODTÜ karşılığı:** Araştırmacılar, LLM yargıçların insan anotasyoncülerle örtüşme oranının özellikle kültürel sağduyu ve akıcılık kriterlerinde ciddi biçimde düştüğünü göstermişlerdir. Bu, otomatik değerlendirme sistemlerinin kültüre özgü nüansları yakalayamadığı anlamına gelmektedir.

**Bağlantı:** Bu projedeki DistilBERT modeli bir LLM değildir, ancak temel ilke aynıdır: bir makine öğrenmesi modeli, eğitim verisindeki etiketlerin varsaydığı kültürel ve editöryal sezgiyi içselleştiremez. ODTÜ'nün bulgusu, daha güçlü modellerin (GPT-4o dahil) bile kültürel sağduyu gerektiren görevlerde insan performansının gerisinde kaldığını göstermektedir. Bu, "daha büyük model = daha iyi sonuç" varsayımının, veri kalitesi düşük olduğunda geçerli olmadığının akademik kanıtıdır.

---

### 6.5. Dilbilgisel Doğruluk ↔ Gürültülü Metin Girişi

**Projedeki gözlem:** Girdi metni ortalama 210 karakter, 45 token uzunluğundadır ve yalnızca `title + abstract`'tan oluşmaktadır. Bu kısalık, modelin karar vermesi için yeterli bağlam sağlamamaktadır — özellikle "Gündem" ile diğer kategoriler arasındaki ayrımın genellikle haberin detaylarında (content) yer aldığı düşünüldüğünde.

**ODTÜ karşılığı:** Makalenin "Cohesion and Coherence" ile "Comprehensibility, Fluency, and Ambiguity" kriterleri, metnin bütünlüklü ve anlam bütünlüğüne sahip olmasını değerlendirmektedir. Çeviriye dayalı veri setlerinde kesik veya bağlamından kopuk metinlerin bu kriterlerde düşük puan aldığı tespit edilmiştir.

**Bağlantı:** Bu projedeki kısıtlı metin girişi (title+abstract) bir tasarım tercihidir, ancak etkisi ODTÜ'nün tespit ettiği bağdaşıklık sorunlarıyla paralel bir sonuç doğurmaktadır: model yeterli bağlamdan yoksun kaldığında, hangi kategoriye ait olduğu belirsiz olan metinleri tutarlı biçimde sınıflandıramamaktadır.

---

### 6.6. Değerlendirme Metodolojisi: Eşik Bazlı Kalite Ölçümü

**Projedeki gözlem:** Hata analizi, hata matrisinin ötesinde entropi analizi, asimetrik akış paterni tespiti ve epoch bazlı precision/recall ayrışması gibi çok boyutlu bir değerlendirme çerçevesi kullanmıştır.

**ODTÜ karşılığı:** Araştırmacılar, her kriter için %90 doğruluk eşiğini sezgisel (heuristic) bir kalite standardı olarak belirlemiş ve veri setlerini bu eşik üzerinden değerlendirmiştir. Fleiss' Kappa'nın paradokslarını aşmak için Robust Fleiss' Kappa (permütasyon tabanlı) yöntemi kullanılmıştır.

**Bağlantı:** Her iki çalışma da "tek bir metrik yeterli değildir" prensibinden hareket etmektedir. ODTÜ altı kriter tanımlarken, bu proje altı kısıtlayıcı faktör belirlemiştir. Bu paralel yapı, Türkçe NLP'de veri kalitesi değerlendirmesinin çok boyutlu bir yaklaşım gerektirdiğini göstermektedir.

---

## 7. Sonuç ve Tartışma

### 7.1. ODTÜ Çalışmasının Bu Proje İçin Anlamı

ODTÜ çalışması, bu projenin temel tezini — "sorun modelde değil, veride" — bağımsız ve sistematik biçimde doğrulayan bir akademik kanıt niteliğindedir. Profesyonel anotasyoncülerle titizlikle etiketlenmiş benchmark veri setlerinin bile %70'i kalite kriterlerini karşılayamıyorsa, haber sitelerinin otomatik kategori etiketlerinden oluşan bir veri setinin çok daha yüksek gürültü oranına sahip olması kaçınılmazdır.

Bu proje için tahmini teorik üst sınır olan ~%85-87 accuracy ve ~%82-84 F1-macro, ODTÜ'nün bulguları ışığında daha da anlamlı hale gelmektedir: bu sınır, model kapasitesinin değil, veri setinin taksonomik tasarımının bir fonksiyonudur.

### 7.2. Genelleştirilebilir Çıkarımlar

Her iki çalışmanın ortaklaşa işaret ettiği yapısal sorunlar Türkçe NLP ekosistemine özgü değildir, ancak Türkçe gibi düşük kaynaklı dillerde daha şiddetli hissedilmektedir:

**Veri taksonomisi, model mimarisinden önce gelir.** Bu projedeki DistilBERT (68M parametre), ODTÜ'nün test ettiği GPT-4o'dan çok daha küçük bir modeldir. Ancak her iki durumda da performans tavanını belirleyen faktör model kapasitesi değil, verinin kalitesidir.

**Etiket mirası görünmez bir borçtur.** İster çeviriden (ODTÜ'nün bulgusu), ister editöryal gelenekten (bu projenin bulgusu) kaynaklansın, ham etiketler doğrudan kullanıldığında sistematik gürültü kaçınılmazdır.

**Kültürel bağlam öğrenilemez, ancak tasarlanabilir.** Türk medyasındaki "Gündem" ve "Yaşam" gibi kültüre özgü artık kategoriler, hiçbir model tarafından tutarlı biçimde öğrenilemez — çünkü kavramın kendisi tutarsızdır.

### 7.3. Önerilen İyileştirme Yol Haritası

ODTÜ'nün altı kriterlik çerçevesinden esinlenerek, bu proje için önerilen adımlar şunlardır:

**Kısa vadede (veri temizliği):** Gündem ve Yaşam kategorilerinden rastgele 100'er örnek çekilip ODTÜ'nün cevap doğruluğu kriteri uygulanarak elle kontrol edilmesi. Bu denetim, hata matrisindeki asimetrik akış paternini somut verilerle açıklayacaktır.

**Orta vadede (taksonomi revizyonu):** "Gündem" kategorisinin alt-topic'lere ayrıştırılması veya diğer kategorilerle örtüşen örneklerin yeniden etiketlenmesi. Özellikle "Türkiye" etiketli 89.599 örneğin tematik dağılımının analiz edilmesi kritik önem taşımaktadır.

**Uzun vadede (metin zenginleştirme):** `content` alanının modele eklenmesi ile metin uzunluğunun ortalama 45 tokenden anlamlı bir düzeye çıkarılması. Bu durumda `MAX_LEN` gerçek bir kısıt haline gelecek ve truncation stratejisi yeniden değerlendirilmelidir.

---

## 8. Referanslar

Cengiz, A. A., Sever, A. K., Ümütlü, E. E., Erdem, N. Ş., Aytan, B., Tufan, B., Topraksoy, A., Darıcı, E., & Toraman, Ç. (2025). Evaluating the Quality of Benchmark Datasets for Low-Resource Languages: A Case Study on Turkish. *Proceedings of the Fourth Workshop on Generation, Evaluation and Metrics (GEM² 2025)*, 471–487. ACL.  
Erişim: [https://aclanthology.org/2025.gem-1.41](https://aclanthology.org/2025.gem-1.41)  
GitHub: [https://github.com/metunlp/llmevaluation](https://github.com/metunlp/llmevaluation)

Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*.

Schweter, S. (2020). BERTurk — BERT models for Turkish. GitHub: [https://github.com/stefan-it/turkish-bert](https://github.com/stefan-it/turkish-bert)

---

*Bu dokümantasyon, projenin teknik bir özeti ile ODTÜ NLP Lab'ın ACL 2025 GEM Workshop'ta sunduğu veri kalitesi çalışmasının proje bağlamındaki yorumunu bir arada sunmak amacıyla hazırlanmıştır.*
