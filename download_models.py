import os
import urllib.request

MODELS_DIR = "models"
MODELS = {
    # Fast Neural Style Transfer ONNX Models (from ONNX Model Zoo)
    "candy.onnx": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/candy-9.onnx",
    "mosaic.onnx": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/mosaic-9.onnx",
    "udnie.onnx": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/udnie-9.onnx",
    "rain_princess.onnx": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/rain-princess-9.onnx",
    "pointilism.onnx": "https://github.com/onnx/models/raw/main/validated/vision/style_transfer/fast_neural_style/model/pointilism-9.onnx",
    
    # MediaPipe Hand Tracking Task Model
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    
    # MediaPipe Image Segmentation Model (for Magic Mirror)
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
}

def download_models():
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        
    for name, url in MODELS.items():
        filepath = os.path.join(MODELS_DIR, name)
        if not os.path.exists(filepath):
            print(f"Downloading {name}...")
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f"Successfully downloaded {name}")
            except Exception as e:
                print(f"Failed to download {name}: {e}")
        else:
            print(f"{name} already exists.")

if __name__ == "__main__":
    download_models()
