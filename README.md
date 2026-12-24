# Helmet-detection benchmark for IoT nodes

Code and results for the paper **"Lightweight Object Detection for IoT-Based Safety Monitoring: Accuracy-Latency Trade-offs of YOLO Variants under Quantization and Low-Light Preprocessing"** (Bhansali, Goswami, Mehta; Jodhpur Institute of Engineering and Technology).

## Contents
| Folder | What it holds |
|---|---|
| `notebooks/01_main_benchmark.ipynb` | Main experiment (Google Colab): training of YOLOv8n / YOLO11n / YOLOv5nu on the original 70/15/15 split (3 seeds), ONNX export, FP32 / FP16 / INT8, preprocessing ablation, MQTT event-vs-frame simulation, alert correctness |
| `notebooks/02_revision_experiments.ipynb` | Revision experiments: operator profiling of INT8, quantization variants, 5-fold grouped cross-validation, SSDLite320 baseline, severity sweep, hardware-independent cost, real-night pilot |
| `edge/edge_bench.py` | Stand-alone latency benchmark to repeat the measurement on a Raspberry Pi or Jetson (not run for the paper) |
| `results/main_split/` | Result files of notebook 01 |
| `results/revision/` | Result files of notebook 02 (cross-validation, profiling, SSDLite, severity sweep, real-night pilot) |
| `figures/` | Figures used in the paper |
| `data/night_photos_attribution.csv` | Title, author, licence, Wikimedia Commons page and the label used for each of the 73 real night photographs of the pilot |

## Data (not included)
* **Training/evaluation data:** Kaggle "Smart Helmet Detection using YOLO V8" (MIT licence): https://www.kaggle.com/datasets/anushkagovindkadam/smart-helmet-detection-using-dl. Download the zip and upload it to `/content` (or `MyDrive/helmet_iot/`) before running the notebooks. The notebooks rebuild the splits deterministically (seed 42; images that share a source name, i.e. the text before `.rf.`, stay in the same subset).
* **Real night photographs:** open-licence photographs from Wikimedia Commons. The images are not redistributed here; `data/night_photos_attribution.csv` lists author, licence and source page for each photo (most are CC BY or CC BY-SA, so credit the author if you reuse them). Image-level labels were made by one author and are listed in the `label` column.

## How to reproduce
1. Open `notebooks/01_main_benchmark.ipynb` in Google Colab (GPU runtime), upload the dataset zip, run all cells.
2. Open `notebooks/02_revision_experiments.ipynb`, run section 0 (setup), then A (profiling), B (cross-validation), C (SSDLite), D (brightness), G (severity sweep, cost, real-night pilot). Long jobs save their progress to Google Drive and skip finished work after a disconnect.
3. For a real edge device, copy `edge/edge_bench.py` to the board with two folders next to it: `onnx/` (the exported `*_fp32.onnx` and `*_int8.onnx` models) and `images/` (about 100 test images), then run `python3 edge_bench.py`; it writes `edge_latency.csv`. Notebook 02 (section E) builds this kit as `edge_kit.zip`.

## Environment
Python 3.13, PyTorch 2.11, Ultralytics 8.4.192, ONNX Runtime 1.31.1, OpenCV 5.0, Mosquitto 2.0.18 (Ubuntu 24.04 package), NVIDIA Tesla T4 (training), two-thread Intel Xeon CPU (latency). Exact versions are in `results/main_split/versions.json`.

## Notes and limitations
* Latency was measured on a shared cloud CPU with two threads, not on an embedded board; that CPU reported no VNNI integer dot-product instructions, which explains why INT8 was not faster (see `results/revision/int8_profile_ops.csv`).
* The real-night pilot has only 28 usable images (4 with a violation) and one labeller; it is a pilot, not an accuracy estimate.
* Ultralytics is licensed under AGPL-3.0; trained weights are not included.

## Citation
Please cite the paper (details to be added after publication) and credit the Kaggle dataset and the Wikimedia photographs as described above.
