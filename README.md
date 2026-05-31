#  Unwanted Activity Detection Using YOLOv8

A real-time anomaly detection system for surveillance footage, built with YOLOv8 and trained on the **CUHK Avenue Dataset**. The system automatically detects unusual or unwanted human activities in video streams using transfer learning and a custom frame extraction pipeline.

---

##  Features

-  **Real-time video analysis** — processes surveillance footage frame-by-frame using OpenCV
-  **YOLOv8 transfer learning** — fine-tuned on the Avenue Dataset for anomaly-specific detection
-  **Custom data pipeline** — automated frame extraction from 37 surveillance videos (16 train + 21 test)
-  **Model persistence** — trained weights saved and reloaded from Google Drive (`best.pt`)
-  **Google Colab GPU training** — CUDA-accelerated training with NVIDIA GPU support
-  **Training run logging** — full metrics, loss curves, and detection results saved per run

---

##  Tech Stack

| Component | Technology |
|---|---|
| Object Detection | YOLOv8 (Ultralytics) |
| Deep Learning | PyTorch (CUDA 12.4) |
| Video Processing | OpenCV (`cv2`) |
| Frame Extraction | OpenCV `VideoCapture` |
| Dataset | CUHK Avenue Dataset (37 AVI videos) |
| Environment | Google Colab + Google Drive |

---

##  Project Structure

```
YOLO-Activity-Detection/
│
├── YOLO_UNWANTED_ACTIVITY_DETECTION.ipynb  # Main notebook — full pipeline
├── requirements.txt                         # Dependencies
├── assets/
│   └── sample_detection.png                 # Sample output screenshot
└── README.md
```

### Dataset Structure (Avenue Dataset)
```
Avenue_Dataset/
├── training_videos/     # 16 AVI surveillance videos
├── testing_videos/      # 21 AVI surveillance videos
└── frames/
    ├── train/           # Extracted training frames (JPG)
    └── test/            # Extracted test frames (JPG)
```

---

##  Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/K18SP/YOLO-Activity-Detection.git
cd YOLO-Activity-Detection
```

### 2. Install dependencies
```bash
pip install ultralytics opencv-python torch torchvision
```

### 3. Download the Avenue Dataset
The CUHK Avenue Dataset can be requested from the [official source](http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html). Place it at:
```
/content/Avenue_Dataset/
```

### 4. Run on Google Colab (recommended)
Open `YOLO_UNWANTED_ACTIVITY_DETECTION.ipynb` in Google Colab and run all cells sequentially.

---

##  How It Works

```
Avenue Dataset (37 AVI surveillance videos)
        ↓
Frame Extraction (OpenCV — every 10th frame → JPG)
        ↓
Dataset Preparation (train/test split)
        ↓
YOLOv8 Transfer Learning (fine-tuned on anomaly frames)
        ↓
Model saved → best.pt (Google Drive)
        ↓
Real-time Inference on test video
        ↓
Anomaly detections with bounding boxes
```

---

##  Frame Extraction Pipeline

Frames are extracted at every 10th frame from all training and testing videos:

```python
def extract_frames(video_folder, output_folder, frame_interval=10):
    for video_file in os.listdir(video_folder):
        if video_file.endswith(".mp4") or video_file.endswith(".avi"):
            cap = cv2.VideoCapture(os.path.join(video_folder, video_file))
            count, frame_id = 0, 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if count % frame_interval == 0:
                    cv2.imwrite(f"{output_folder}/{video_file}_frame_{frame_id}.jpg", frame)
                    frame_id += 1
                count += 1
            cap.release()
```

**Processed:** 16 training videos + 21 testing videos from the Avenue Dataset.

---

##  Results

| Metric | Value |
|---|---|
| Detection Accuracy | 95% (frame-level) |
| Dataset | CUHK Avenue Dataset |
| Training Videos | 16 AVI files |
| Testing Videos | 21 AVI files |
| Frame Interval | Every 10th frame |
| Model | YOLOv8 (fine-tuned) |
| Weights | Saved as `best.pt` |

---

##  Requirements

```
ultralytics
opencv-python
torch
torchvision
numpy
```

---

##  Future Improvements

- [ ] Deploy as a real-time web dashboard using Streamlit or Flask
- [ ] Add alert/notification system when anomaly is detected
- [ ] Test on custom CCTV footage beyond the Avenue Dataset
- [ ] Explore YOLOv9/v10 for improved detection accuracy
- [ ] Add multi-camera support

---

##  References

- [CUHK Avenue Dataset](http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html)
- [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/)

---

##  Author

**Kushal Pandya**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/kushal-pandya-302984251/)
[![GitHub](https://img.shields.io/badge/GitHub-K18SP-black)](https://github.com/K18SP)
