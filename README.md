# Human Pose Analysis

Bu projede staj çalışmam kapsamında MediaPipe, OpenPose, MMPose ve DeeperCut'ın bebek görüntülerinde çıkardığı vücut noktalarını karşılaştırıyorum. Hocamın yönlendirmesiyle aşama aşama ilerliyorum. Önce noktaların nasıl çıkarıldığını ve sonuçların nasıl karşılaştırılacağını çalıştım; ardından bu noktalardan CSV verileri hazırladım.

## 1. İlk video karşılaştırması

`baby_test.mp4` üzerinde MediaPipe, OpenPose ve MMPose'u tam videoda, DeeperCut'ı ilk 10 saniyede çalıştırdım. Dört yöntemin aynı bölümdeki sonuçlarını yan yana karşılaştırdım.

## 2. Resimlerden özellik çıkarma

Test videosundan beş sırtüstü (SUPINE), beş yan yatış (SIDE_LYING) örneği seçtim. Bu pozisyon adları resim seçimi için kullandığım gözlem notlarıdır; model tahmini değildir.

Dört kütüphanede sağ ve sol omuz, dirsek, el bileği, kalça, diz ve ayak bileğini eşledim. Aynı 12 eklem için yalnız x,y kullandım; z değerini almadım.

Her resim için üç şekilde özellik çıkardım:

1. **Koordinatlar:** 24 x,y değeri, piksel cinsinden.
2. **Açılar:** Kosinüs teoremiyle hesaplanan 12 eklem ve gövde açısı.
3. **Oranlar:** 21 mesafenin gövde uzunluğuna oranı. Referans olarak omuzların orta noktası ile kalçaların orta noktası arasındaki mesafeyi kullandım.

Her kütüphane için üç ayrı CSV ve bu 57 özelliği bir arada tutan bir birleşik CSV oluşturdum. Her resim bir satırdır. Hazır pose modellerini kullandım; bu resim çalışmasında yeni bir sınıflandırıcı eğitmedim ve noktaları elle düzeltmedim. Bulunamayan noktaları ve bunlara bağlı hesaplanamayan değerleri boş bıraktım.

[Özellik çıkarma kodunun kullanım notları](docs/image_feature_dataset_v2.md) depoda bulunuyor. Girdi görüntülerini ve bunlardan ürettiğim veri dosyalarını yerelde tutuyorum.

## 3. Video karşılaştırma arayüzü

Karşılaştırmayı farklı videolarda da yapabilmek için yerel bir arayüz hazırladım. Bir klasördeki videoları listeleyip sırayla işletebiliyorum. Hangi kütüphanelerin çalışacağını ve kaç karede bir örnek alınacağını arayüzden seçiyorum. Örneğin kare aralığını 5 seçtiğimde 0, 5, 10, 15 şeklinde ilerliyor; bu ayar videonun FPS değerini değiştirmiyor.

![Video karşılaştırma arayüzünün veri yüklenmeden önceki görünümü](docs/images/pose-comparison-empty.jpg)

Her kütüphaneye aynı örnek kareyi veriyorum ve sonuçları yan yana gösteriyorum. Varsayılan görünümde MediaPipe'ın 33, OpenPose BODY_25'in 25, MMPose ve DeeperCut'ın COCO düzenindeki 17 noktası kullanılıyor. Önceki resim çalışmasıyla karşılaştırabilmek için ortak 12 eklemi gösteren ayrı bir seçenek de var.

Arayüzde bu karede kaç noktaya koordinat döndüğünü, düşük skorları ve görüntü dışına düşen noktaları inceleyebiliyorum. Video özeti, video bazlı takip ve toplu sonuçları ayrı sekmelerden açıyorum. İşlem sürerken hangi videonun ve kütüphanenin çalıştığını, kaç örneğin tamamlandığını görebiliyorum. Görüntüleri büyütme, noktaları gizleme ve açık/koyu tema seçenekleri de var.

Her video için kare sayımlarını `frame_counts.csv`, toplamları `summary.csv`, modelin kendi nokta numaralarıyla x,y koordinatlarını `native_keypoints.csv` dosyasında tutuyorum. Bu dosyalarda dört kütüphanenin satırları `library` sütunuyla ayrılıyor. Karşılaştırma görüntülerini de MP4 olarak kaydedebiliyorum.

Videoları bilgisayarımdan veya Google Drive’dan seçebiliyorum. Drive seçimi varsayılan tarayıcıda açılıyor; seçtiğim video ya da ZIP bilgisayara inip listeye ekleniyor. ZIP içindeki videolar otomatik çıkarılıyor, karşılaştırmayı ayrıca başlatıyorum. Kullandığım hesaptan video aktarımını ve işlemeyi denedim. Farklı Google hesaplarıyla kullanımı henüz denemedim. Drive şu anda video almak için; sonuçları buluta yüklemiyorum.

Buradaki nokta sayısı **doğruluk oranı değil**. Bir noktanın koordinatının dönmesi, anatomik olarak doğru yere konduğunu göstermiyor. Kütüphanelerin skorları da aynı anlama gelmiyor. Bu yüzden sayımların yanında çizimleri de kontrol ediyorum. Bu arayüz şu anda nokta çıkarma sonuçlarını karşılaştırıyor; SUPINE veya SIDE_LYING tahmini üretmiyor.

## 4. Hareket aralıklarını etiketleme

![Anotasyon ekranının veri yüklenmeden önceki görünümü](docs/images/pose-annotation-empty.jpg)

Anotasyon sekmesinde videonun zaman çizelgesinden bir aralık seçip yan taraftan hareketini belirliyorum. Hareket adlarını ve renklerini değiştirebiliyor, yeni hareketler ekleyebiliyorum. Kaydettiğim aralıklar çizelgede kendi renkleriyle görünüyor.

Bu etiketler benim gözlem kayıtlarım; model tahmini değil. Kayıtları yerel SQLite veritabanında tutuyorum. Aralık eklediğimde, değiştirdiğimde veya sildiğimde o videonun anotasyon CSV’si de güncelleniyor. CSV aktarımında sorun olursa arayüzde durumunu görebiliyorum. Modelin çıkardığı noktaları bu etiketlerle değiştirmiyorum.

## Çalıştırma

Arayüzü mevcut macOS çalışma ortamımda şu komutla açıyorum:

```bash
.venv_mediapipe/bin/python -B app/pose_comparison_v1/server.py --port 8765
```

Tarayıcı adresi: `http://127.0.0.1:8765`. Terminalde `Ctrl+C` ile kapatılabilir.

Çalıştırmak için MediaPipe ve MMPose Python ortamları, model ağırlıkları, OpenPose kurulumu ve FFmpeg gerekiyor. DeeperCut için ayrıca Docker'ın çalışması ve yerel `pose-tf14:latest` imajının bulunması gerekiyor; yalnızca Docker'ı açmak yeterli değil. Bu ortamlar, ağırlıklar ve girdi videoları GitHub'a dahil değil, bu yüzden depoyu indirmek tek başına dört kütüphaneyi çalıştırmaya yetmiyor.

Arayüz kodları [app/pose_comparison_v1](app/pose_comparison_v1/) klasöründe, video işleme kodu [pose_video_comparison_v1.py](scripts/pose_video_comparison_v1.py) dosyasında. Karşılaştırmalar `outputs/library_comparison_app/runs/`, anotasyon veritabanı `outputs/library_comparison_app/annotations.sqlite3`, anotasyon CSV’leri ise `outputs/library_comparison_app/annotations_csv/` altında yerelde tutuluyor.

Drive bağlantısı için uygulamaya ait Google OAuth tanımını [ayar scriptiyle](scripts/configure_drive_application_v1.py) bir kez ekliyorum. Bu, uygulamayı dağıtan kişinin ayarı; her kullanıcıdan ayrı Google Cloud projesi açmasını beklemiyorum. Google uygulama ayarı ve kullanıcı verileri bu depoda bulunmuyor.

## Kontroller

Resim çalışmasında CSV değerlerini ham noktalarla ve ayrı açı/mesafe hesaplarıyla kontrol ettim. MediaPipe ve MMPose 120 ortak noktanın tamamında, OpenPose 119'unda, DeeperCut 75'inde sayısal değer verdi. Bu, 10 resimlik küçük bir denemenin nokta doluluğu; bağımsız test başarısı olarak değerlendirmiyorum. Yüksek görünürlük değeri de noktanın doğru yerleştiğini garanti etmiyor. Açı ve oranlar eşit ölçeklemeye dayanıklı olsa da kamera açısı değiştiğinde değişebilir.

Video işleme ve yerel sunucu için yazdığım kontroller; örnekleme, nokta eşleme, sayım ve yarıda kalan işlemler gibi yazılım davranışlarını denetliyor. Anotasyon, zaman çizelgesi, CSV kaydı ve Drive aktarımı için de ayrı kontroller var. Bunlar modellerin noktaları doğru yere koyduğunu ölçen testler değil.

```bash
.venv_mediapipe/bin/python -B scripts/test_pose_video_comparison_v1.py
.venv_mediapipe/bin/python -B scripts/test_pose_comparison_server_v1.py
```
