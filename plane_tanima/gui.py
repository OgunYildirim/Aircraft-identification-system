import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import threading
import time
import csv
from datetime import datetime
import os

# --- MODEL AYARLARI ---
MODEL_PATH = "runs/detect/ucak_tanima/weights/best.pt"
try:
    MODEL = YOLO(MODEL_PATH)
except:
    print("Model bulunamadı, 'yolov8n.pt' indiriliyor...")
    MODEL = YOLO("yolov8n.pt")

# Global değişkenler
cap = None
stop_thread = False

class PlaneDetectorApp:
    def __init__(self, master):
        self.master = master
        master.title("YOLOv8 Uçak Tespit Sistemi")

        # PENCERE KAPATILINCA TETİKLENECEK OLAY
        master.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.video_panel = tk.Label(master)
        self.video_panel.pack(padx=10, pady=10)

        self.btn_frame = ttk.Frame(master)
        self.btn_frame.pack(pady=10)

        self.load_btn = ttk.Button(self.btn_frame, text="Video Yükle ve Başlat", command=self.load_video)
        self.load_btn.grid(row=0, column=0, padx=5)

        self.stop_btn = ttk.Button(self.btn_frame, text="Durdur", command=self.stop_detection, state=tk.DISABLED)
        self.stop_btn.grid(row=0, column=1, padx=5)
        
        self.current_image = None 
        self.display_default_image()
        
        # İstatistik değişkenleri
        self.fps = 0
        self.plane_count = 0
        self.avg_confidence = 0
        self.processing_time = 0
        self.frame_times = []  # FPS hesaplama için
        self.last_time = time.time()
        
        # CSV Rapor için veri toplama
        self.detailed_data = []  # Her frame için detaylı veri
        self.summary_data = []   # Sadece tespit olan frame'ler
        self.frame_number = 0
        self.total_detections = 0
        self.video_start_time = None
        self.video_name = ""
        self.all_confidences = []  # Tüm güven skorları
        self.all_fps_values = []   # Tüm FPS değerleri
        self.all_processing_times = []  # Tüm işlem süreleri
        
        # GUI döngüsü başlat
        self.update_gui_loop()

    def display_default_image(self):
        from PIL import ImageDraw, ImageFont
        img = Image.new('RGB', (640, 480), color='black')
        draw = ImageDraw.Draw(img)
        text = "Uçak Tespit Sistemi"
        try:
            font = ImageFont.truetype("arial.ttf", 30)
        except IOError:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (img.width - text_width) / 2
        y = (img.height - text_height) / 2
        draw.text((x, y), text, fill=(255, 255, 255), font=font)

        self.tk_img = ImageTk.PhotoImage(img)
        self.video_panel.config(image=self.tk_img)

    def load_video(self):
        global cap, stop_thread
        self.stop_detection()

        file_path = filedialog.askopenfilename(
            title="Video Seç",
            filetypes=[("Video files", "*.mp4;*.avi;*.mov"), ("All files", "*.*")]
        )

        if not file_path:
            return

        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            messagebox.showerror("Hata", "Video açılamadı.")
            return
        
        # Video bilgilerini kaydet
        self.video_name = os.path.basename(file_path)
        self.video_start_time = datetime.now()
        
        # Veri toplama değişkenlerini sıfırla
        self.detailed_data = []
        self.summary_data = []
        self.frame_number = 0
        self.total_detections = 0
        self.all_confidences = []
        self.all_fps_values = []
        self.all_processing_times = []

        self.load_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        stop_thread = False

        self.thread = threading.Thread(target=self.detect_loop, daemon=True)
        self.thread.start()

    def detect_loop(self):
        global cap, stop_thread
        if cap is None:
            return

        while not stop_thread:
            if cap is None or not cap.isOpened():
                break
            
            # Frame başlangıç zamanı (işlem süresi için)
            frame_start_time = time.time()
                
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO tahmini
            try:
                # Tahmin başlangıç zamanı
                predict_start = time.time()
                results = MODEL.predict(source=frame, conf=0.25, verbose=False)
                predict_end = time.time()
                
                # İşlem süresini hesapla (milisaniye)
                self.processing_time = (predict_end - predict_start) * 1000
                
                filtered_boxes = [b for b in results[0].boxes if b.conf[0] >= 0.5]
                display_frame = frame.copy()
                
                # İstatistikleri güncelle
                self.plane_count = len(filtered_boxes)
                
                # Ortalama güven skorunu hesapla
                if self.plane_count > 0:
                    total_conf = sum([b.conf[0].item() for b in filtered_boxes])
                    self.avg_confidence = (total_conf / self.plane_count) * 100
                else:
                    self.avg_confidence = 0
                
                # Frame boyutunu al (ölçeklendirme için referans)
                frame_height, frame_width = frame.shape[:2]
                frame_area = frame_width * frame_height
                
                # Frame numarasını artır
                self.frame_number += 1
                current_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                # Her tespit için veri kaydet
                for box in filtered_boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    class_id = int(box.cls[0])
                    class_name = results[0].names[class_id]
                    confidence = box.conf[0].item()
                    
                    # Kutucuk boyutunu hesapla (uçağın yakınlık göstergesi)
                    box_width = x2 - x1
                    box_height = y2 - y1
                    box_area = box_width * box_height
                    
                    # Kutucuk alanının frame alanına oranı (0-1 arası normalize)
                    area_ratio = (box_area / frame_area) * 100  # Yüzde olarak
                    
                    # Mesafe kategorisi belirle
                    if area_ratio > 15:
                        distance_category = "Yakin"
                    elif area_ratio > 5:
                        distance_category = "Orta"
                    else:
                        distance_category = "Uzak"
                    
                    # Detaylı veri kaydet (her tespit için)
                    detection_record = {
                        'Zaman': current_timestamp,
                        'Frame_No': self.frame_number,
                        'Ucak_ID': self.total_detections + 1,
                        'Guven_Skoru': round(confidence * 100, 2),
                        'X1': x1,
                        'Y1': y1,
                        'X2': x2,
                        'Y2': y2,
                        'Genislik': box_width,
                        'Yukseklik': box_height,
                        'Alan_Orani': round(area_ratio, 2),
                        'Mesafe': distance_category,
                        'FPS': round(self.fps, 1),
                        'Islem_Suresi': round(self.processing_time, 1)
                    }
                    self.detailed_data.append(detection_record)
                    self.all_confidences.append(confidence * 100)
                    self.total_detections += 1
                    
                    # Ölçeklendirme faktörü hesapla (min: 0.2, max: 1.0)
                    # Küçük kutucuklar için minimum değer, büyük kutucuklar için maksimum
                    scale_factor = min(1.0, max(0.2, (area_ratio / 100) * 20))
                    
                    # Çizgi kalınlığını ölçeklendir (1-5 piksel arası)
                    thickness = int(1 + scale_factor * 4)
                    
                    # Font boyutunu ölçeklendir (0.4-1.2 arası)
                    font_scale = 0.4 + scale_factor * 0.8
                    
                    # Font kalınlığını ölçeklendir (1-3 arası)
                    font_thickness = int(1 + scale_factor * 2)
                    
                    # Label oluştur
                    label = f"{class_name} {confidence*100:.1f}%"
                    
                    # Kutucuğu çiz (ölçeklendirilmiş kalınlıkla)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), thickness)
                    
                    # Yazı boyutunu hesapla (arka plan için)
                    (text_width, text_height), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
                    )
                    
                    # Yazı arka planı çiz (daha okunabilir olması için)
                    cv2.rectangle(
                        display_frame,
                        (x1, y1 - text_height - baseline - 5),
                        (x1 + text_width, y1),
                        (0, 255, 0),
                        -1  # Dolu dikdörtgen
                    )
                    
                    # Yazıyı çiz (ölçeklendirilmiş font ile)
                    cv2.putText(
                        display_frame, 
                        label, 
                        (x1, y1 - baseline - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        font_scale, 
                        (0, 0, 0),  # Siyah yazı (yeşil arka plan üzerinde)
                        font_thickness
                    )
                
                # Özet veri kaydet (sadece tespit olan frame'ler)
                if self.plane_count > 0:
                    summary_record = {
                        'Zaman': current_timestamp,
                        'Frame_No': self.frame_number,
                        'Ucak_Sayisi': self.plane_count,
                        'Ort_Guven': round(self.avg_confidence, 2),
                        'FPS': round(self.fps, 1),
                        'Islem_Suresi': round(self.processing_time, 1)
                    }
                    self.summary_data.append(summary_record)
                
                # Performans metriklerini kaydet
                self.all_fps_values.append(self.fps)
                self.all_processing_times.append(self.processing_time)
                
                # ========== İSTATİSTİK PANELİ ÇİZ ==========
                # Panel arka planı (sol üst köşe)
                panel_height = 120
                panel_width = 280
                overlay = display_frame.copy()
                cv2.rectangle(overlay, (10, 10), (10 + panel_width, 10 + panel_height), 
                             (0, 0, 0), -1)
                # Yarı saydam efekt
                cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
                
                # İstatistik metinleri
                stats_font = cv2.FONT_HERSHEY_SIMPLEX
                stats_font_scale = 0.6
                stats_thickness = 2
                stats_color = (0, 255, 0)  # Yeşil
                
                y_offset = 35
                line_spacing = 25
                
                # FPS
                cv2.putText(display_frame, f"FPS: {self.fps:.1f}", 
                           (20, y_offset), stats_font, stats_font_scale, stats_color, stats_thickness)
                
                # Tespit edilen uçak sayısı
                cv2.putText(display_frame, f"Ucak Sayisi: {self.plane_count}", 
                           (20, y_offset + line_spacing), stats_font, stats_font_scale, stats_color, stats_thickness)
                
                # Ortalama güven skoru
                cv2.putText(display_frame, f"Ort. Guven: {self.avg_confidence:.1f}%", 
                           (20, y_offset + line_spacing * 2), stats_font, stats_font_scale, stats_color, stats_thickness)
                
                # İşlem süresi
                cv2.putText(display_frame, f"Islem: {self.processing_time:.1f} ms", 
                           (20, y_offset + line_spacing * 3), stats_font, stats_font_scale, stats_color, stats_thickness)
                
                # FPS hesaplama
                current_time = time.time()
                frame_time = current_time - self.last_time
                self.last_time = current_time
                
                # Son 30 frame'in ortalamasını al (daha stabil FPS)
                self.frame_times.append(frame_time)
                if len(self.frame_times) > 30:
                    self.frame_times.pop(0)
                
                if len(self.frame_times) > 0:
                    avg_frame_time = sum(self.frame_times) / len(self.frame_times)
                    self.fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0

                cv2image = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                self.current_image = Image.fromarray(cv2image)
            except Exception as e:
                print(f"İşleme hatası: {e}")
                break

        # Video doğal olarak bittiğinde CSV'leri oluştur (manuel durdurma değilse)
        if not stop_thread and len(self.detailed_data) > 0:
            self.export_to_csv()
        self.cleanup_resources()

    def update_gui_loop(self):
        # Eğer pencere yok edildiyse döngüyü durdur
        try:
            if not self.master.winfo_exists():
                return
        except:
            return

        if self.current_image is not None:
            self.tk_img = ImageTk.PhotoImage(self.current_image)
            self.video_panel.config(image=self.tk_img)

        global cap
        if cap is None and self.load_btn['state'] == tk.DISABLED:
             self.cleanup_gui()

        self.master.after(30, self.update_gui_loop)

    def stop_detection(self):
        """Video akışını durdurur ve raporları oluşturur."""
        global stop_thread
        stop_thread = True
        # Thread'in bitmesi için kısa bir süre tanı
        time.sleep(0.2)
        
        # Manuel durdurma durumunda da raporları oluştur
        if len(self.detailed_data) > 0:
            self.export_to_csv()

    def cleanup_resources(self):
        global cap
        if cap:
            cap.release()
            cap = None
        self.current_image = None
    
    def export_to_csv(self):
        """Video analizi bittiğinde 3 farklı rapor oluşturur."""
        if len(self.detailed_data) == 0:
            print("Hiç tespit yapılmadı, rapor oluşturulmadı.")
            return
        
        # Raporlar klasörü oluştur
        report_dir = "raporlar"
        if not os.path.exists(report_dir):
            os.makedirs(report_dir)
        
        # Zaman damgası ile dosya adları
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. DETAYLI RAPOR (Her tespit için satır)
        detailed_file = os.path.join(report_dir, f"detayli_rapor_{timestamp}.csv")
        try:
            with open(detailed_file, 'w', newline='', encoding='utf-8-sig') as f:
                if len(self.detailed_data) > 0:
                    writer = csv.DictWriter(f, fieldnames=self.detailed_data[0].keys())
                    writer.writeheader()
                    writer.writerows(self.detailed_data)
            print(f"✅ Detaylı rapor kaydedildi: {detailed_file}")
        except Exception as e:
            print(f"❌ Detaylı rapor hatası: {e}")
        
        # 2. ÖZET RAPOR (Sadece tespit olan frame'ler)
        summary_file = os.path.join(report_dir, f"ozet_rapor_{timestamp}.csv")
        try:
            with open(summary_file, 'w', newline='', encoding='utf-8-sig') as f:
                if len(self.summary_data) > 0:
                    writer = csv.DictWriter(f, fieldnames=self.summary_data[0].keys())
                    writer.writeheader()
                    writer.writerows(self.summary_data)
            print(f"✅ Özet rapor kaydedildi: {summary_file}")
        except Exception as e:
            print(f"❌ Özet rapor hatası: {e}")
        
        # 3. İSTATİSTİK RAPORU (Genel özet - TXT formatında)
        stats_file = os.path.join(report_dir, f"istatistikler_{timestamp}.txt")
        try:
            video_end_time = datetime.now()
            total_duration = (video_end_time - self.video_start_time).total_seconds() if self.video_start_time else 0
            
            # İstatistikleri hesapla
            avg_confidence = sum(self.all_confidences) / len(self.all_confidences) if self.all_confidences else 0
            avg_fps = sum(self.all_fps_values) / len(self.all_fps_values) if self.all_fps_values else 0
            avg_processing = sum(self.all_processing_times) / len(self.all_processing_times) if self.all_processing_times else 0
            
            frames_with_detection = len(self.summary_data)
            detection_rate = (frames_with_detection / self.frame_number * 100) if self.frame_number > 0 else 0
            
            # En yüksek güven skorunu bul
            max_confidence = max(self.all_confidences) if self.all_confidences else 0
            max_conf_idx = self.all_confidences.index(max_confidence) if self.all_confidences else 0
            
            # En fazla uçak tespit edilen frame
            max_planes_frame = max(self.summary_data, key=lambda x: x['Ucak_Sayisi']) if self.summary_data else None
            
            with open(stats_file, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("           UÇAK TESPİT SİSTEMİ - ANALİZ RAPORU\n")
                f.write("=" * 60 + "\n\n")
                
                f.write("📹 VİDEO BİLGİLERİ\n")
                f.write("-" * 60 + "\n")
                f.write(f"Video Adı          : {self.video_name}\n")
                f.write(f"Analiz Başlangıç   : {self.video_start_time.strftime('%Y-%m-%d %H:%M:%S') if self.video_start_time else 'N/A'}\n")
                f.write(f"Analiz Bitiş       : {video_end_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Toplam Süre        : {int(total_duration // 60)}:{int(total_duration % 60):02d} dakika\n\n")
                
                f.write("📊 GENEL İSTATİSTİKLER\n")
                f.write("-" * 60 + "\n")
                f.write(f"Toplam Frame Sayısı        : {self.frame_number}\n")
                f.write(f"Tespit İçeren Frame        : {frames_with_detection} (%{detection_rate:.1f})\n")
                f.write(f"Toplam Uçak Tespiti        : {self.total_detections}\n")
                f.write(f"Frame Başına Ort. Tespit   : {self.total_detections / self.frame_number:.2f}\n\n")
                
                f.write("🎯 PERFORMANS METRİKLERİ\n")
                f.write("-" * 60 + "\n")
                f.write(f"Ortalama FPS               : {avg_fps:.1f}\n")
                f.write(f"Ortalama İşlem Süresi      : {avg_processing:.1f} ms\n")
                f.write(f"Ortalama Güven Skoru       : %{avg_confidence:.2f}\n")
                f.write(f"En Yüksek Güven Skoru      : %{max_confidence:.2f}\n\n")
                
                f.write("🏆 ÖZEL İSTATİSTİKLER\n")
                f.write("-" * 60 + "\n")
                if max_planes_frame:
                    f.write(f"En Fazla Uçak              : {max_planes_frame['Ucak_Sayisi']} adet (Frame {max_planes_frame['Frame_No']})\n")
                
                # Mesafe dağılımı
                yakin = sum(1 for d in self.detailed_data if d['Mesafe'] == 'Yakin')
                orta = sum(1 for d in self.detailed_data if d['Mesafe'] == 'Orta')
                uzak = sum(1 for d in self.detailed_data if d['Mesafe'] == 'Uzak')
                
                f.write(f"\n📏 MESAFE DAĞILIMI\n")
                f.write("-" * 60 + "\n")
                f.write(f"Yakın Mesafe Tespitler     : {yakin} (%{yakin/self.total_detections*100:.1f})\n")
                f.write(f"Orta Mesafe Tespitler      : {orta} (%{orta/self.total_detections*100:.1f})\n")
                f.write(f"Uzak Mesafe Tespitler      : {uzak} (%{uzak/self.total_detections*100:.1f})\n\n")
                
                f.write("=" * 60 + "\n")
                f.write("Rapor Oluşturma Zamanı: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + "\n")
                f.write("=" * 60 + "\n")
            
            print(f"✅ İstatistik raporu kaydedildi: {stats_file}")
        except Exception as e:
            print(f"❌ İstatistik raporu hatası: {e}")
        
        # Kullanıcıya bilgi ver
        messagebox.showinfo(
            "Raporlar Oluşturuldu", 
            f"3 adet rapor dosyası oluşturuldu:\n\n"
            f"📄 Detaylı Rapor: {os.path.basename(detailed_file)}\n"
            f"📄 Özet Rapor: {os.path.basename(summary_file)}\n"
            f"📄 İstatistikler: {os.path.basename(stats_file)}\n\n"
            f"Konum: {os.path.abspath(report_dir)}\n\n"
            f"Toplam {self.total_detections} tespit kaydedildi!"
        )

    def cleanup_gui(self):
        self.load_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.display_default_image()

    def on_closing(self):
        """Pencere kapatıldığında her şeyi güvenli bir şekilde durdur."""
        global stop_thread
        stop_thread = True
        
        # Video kaynağını serbest bırak
        self.cleanup_resources()
        
        # Pencereyi yok et
        self.master.destroy()

root = tk.Tk()
app = PlaneDetectorApp(root)
root.mainloop()