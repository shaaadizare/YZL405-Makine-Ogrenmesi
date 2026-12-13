# YZL405 Part 2 — Teknik çalışma dosyaları

## Çalıştırma
1. YZL405_Part2.ipynb dosyasını Google Colab ile açın.
2. Hücreleri yukarıdan aşağıya çalıştırın. İlk hücrede AI4I veri seti ZIP dosyasını yükleyin.
3. Kullanılan kütüphane sürümleri requirements.txt dosyasında kayıtlıdır. Gerekirse ayrı bir hücrede %pip install -r requirements.txt komutunu kullanın (dosya önce ortama yüklenmelidir).
4. Son hücre sonuç arşivini indirir.

## Deney bilgileri
10.000 kayıt; 14 başlangıç sütunu; 339 arıza; eksik değer yok. Kimlik ve arıza türü sütunları çıkarılmış, Type one-hot kodlanmıştır. Tabakalı %80/%20 ayrım, random_state=42. StandardScaler yalnızca eğitim verisi üzerinde fit edilmiştir. Dört model karşılaştırılmıştır.

## Sınırlılıklar
AI4I sentetik bir veri setidir. Gerçek zaman damgası ve arızaya kalan süre bulunmadığından çalışma anlık ikili sınıflandırmadır. Sınıf dengeleme ve zamansal doğrulama uygulanmamıştır. XGBoost 68 arızanın 49'unu tespit etmiştir; 19 arıza kaçırılmıştır. Tek test ayrımı dış doğrulama yerine geçmez. Kategorik kodlama bölme öncesinde yapılmıştır; daha katı bir değerlendirmede kodlayıcı eğitim verisine fit edilmelidir. Bağımsız ortamda hesaplama hücreleri yeniden çalıştırılmıştır; ayrıntılar KONTROL.txt dosyasındadır. Colab yükleme/indirme arayüzü bu ortamda test edilmemiştir.

## Dosyalar
results.csv: ölçümler; üç PNG: deney grafikleri; requirements.txt: Colab kütüphane sürümleri. Notebook orijinal haliyle korunmuştur.
