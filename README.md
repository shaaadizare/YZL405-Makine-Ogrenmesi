# YZL405 – C-MAPSS FD001 güncellemesi

Önceki AI4I çalışmasının devamı. Yeni hedef: 1–30 çevrim içinde arıza riski. NASA simülasyon verisi. Eğitim motor bazında 80/20; ayrı NASA testinde 100 motor. Eşik ve model seçimi doğrulamada yapılmıştır.

Yerel kullanım: `pip install -r requirements.txt`, ardından `python experiment.py` (ZIP aynı klasörde). Colab: CMAPSS_Final_Colab.ipynb dosyasını açıp ZIP yükleyin; tüm hücreleri çalıştırın. Colab uyarlaması henüz canlı Colab ortamında test edilmemiştir.

Lojistik model: doğruluk %98.51, duyarlılık %63.55, F1 %69.87. 25 risk dönemine ulaşan motorun 19'unda doğru alarm. Simülasyon sonuçları saha başarısını kanıtlamaz.

Veri arşivi: https://github.com/DemetraAS/C-MAPSS
