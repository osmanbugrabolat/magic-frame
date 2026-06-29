# ✨ Magic Frame AR

**Magic Frame**, bilgisayar kamerasını kullanarak ellerinizle oluşturduğunuz çerçeve alanına gerçek zamanlı **Yapay Zeka** ve **Artırılmış Gerçeklik (AR)** filtreleri uygulayan yenilikçi bir görüntü işleme projesidir.

Ellerinizin arasındaki boşluğu sihirli bir portala dönüştürün!

## 🚀 Özellikler

* **🖐️ Gerçek Zamanlı El Takibi:** Google MediaPipe altyapısı ile parmak uçlarınızı 3 boyutlu ve gecikmesiz olarak takip eder.
* **🖼️ 15 Farklı Sanat & Görüntü Filtresi:**Sinirsel Stil Transferi ve görüntü işleme algoritmaları ile çerçevenin içini anında bambaşka bir dünyaya dönüştürür.
* **🪞 Sihirli Ayna:** Sizi arka plandan ayırarak etrafınızı profesyonel kameralardaki gibi yoğun şekilde bulanıklaştırır.
* **🚥 Cyberpunk Neon Çerçeve:** Seçtiğiniz tarza göre rengi değişen, fütüristik görünümlü parlayan bir "HUD" çerçevesi çizer.
* **✋ Hareket Algılama:** Efektleri değiştirmek için klavyeye dokunmanıza gerek yok. İki elinizle **çimdik atarak** filtreler arasında sihirli bir şekilde geçiş yapabilirsiniz.

## 🎨 Mevcut Tarzlar (15 Filtre)

Sistem aşağıdaki 15 farklı efekti destekler:
1. 🍬 **Şeker (Candy)** - *Yapay Zeka*
2. 🎨 **Yağlı Boya (Mosaic)** - *Yapay Zeka*
3. 🎭 **Sanatsal (Udnie)** - *Yapay Zeka*
4. 🌧️ **Yağmur Prensesi** - *Yapay Zeka*
5. 🖌️ **Noktalıcılık (Pointilism)** - *Yapay Zeka*
6. 🪞 **Sihirli Ayna** (Arka Plan Bulanıklaştırma) - *MediaPipe*
7. ⬛ **Siyah Beyaz** 
8. 👾 **Oyun Karakteri (Cartoon)**
9. ✏️ **Kara Kalem (Siyah Beyaz)**
10. 🖍️ **Kara Kalem (Renkli)**
11. 💧 **Sulu Boya**
12. 🎞️ **Sepya (Eski Fotoğraf)**
13. 🩻 **Negatif (X-Ray)**
14. 🟩 **Minecraft Piksel**
15. 🔴 **Termal Kamera (Isı Haritası)**

## 🛠️ Kurulum

Proje Python tabanlıdır ve çalışması için bir kaç kütüphaneye ve yapay zeka model dosyasına ihtiyaç duyar.

**1. Gerekli kütüphaneleri yükleyin:**
```bash
pip install -r requirements.txt
```

**2. Yapay Zeka modellerini indirin:**
*(Bu betik gerekli olan ONNX sanat modellerini ve MediaPipe yapay zeka modellerini tek tuşla otomatik indirecektir).*
```bash
python download_models.py
```

## 🎮 Kullanım

Tüm kurulumları tamamladıktan sonra kameranızı açıp sihire başlamak için:
```bash
python main.py
```

### Kontroller
* **Filtre Değiştirmek İçin:** Her iki elinizle kameraya çerçeve yaparken, işaret parmağınızı başparmağınıza değdirip bırakın (Çimdik hareketi).
* **Çıkış Yapmak İçin:** Seçili olan pencere üzerindeyken klavyeden `q` tuşuna basın.

## 📝 Kullanılan Teknolojiler
* [OpenCV (DNN)](https://opencv.org/) - Görüntü işleme ve yapay zeka modellerini çalıştırma
* [Google MediaPipe Tasks API](https://developers.google.com/mediapipe) - El ve insan tespiti (Hand Landmarker & Image Segmenter)
* [ONNX Model Zoo](https://github.com/onnx/models) - Önceden eğitilmiş sanat modelleri

---
*Bu proje açık kaynaklı AI modelleri kullanılarak tasarlanmıştır.*
