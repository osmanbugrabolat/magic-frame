import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os
import argparse
import math
from datetime import datetime

# Style definitions (Total 15 Styles)
STYLE_CANDY = 0
STYLE_MOSAIC = 1
STYLE_UDNIE = 2
STYLE_RAIN_PRINCESS = 3
STYLE_POINTILISM = 4
STYLE_MAGIC_MIRROR = 5
STYLE_BW = 6
STYLE_CARTOON = 7
STYLE_SKETCH_BW = 8
STYLE_SKETCH_COLOR = 9
STYLE_WATERCOLOR = 10
STYLE_SEPIA = 11
STYLE_INVERT = 12
STYLE_PIXEL = 13
STYLE_THERMAL = 14

NUM_STYLES = 15

def apply_onnx_style(frame, net, style_size=(256, 256)):
    """Applies fast neural style transfer to a given frame/crop."""
    h, w = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    blob = cv2.dnn.blobFromImage(rgb_frame, 1.0, style_size, (0, 0, 0), swapRB=False, crop=False)
                                     
    net.setInput(blob)
    output = net.forward()
    
    output = output.reshape((3, output.shape[2], output.shape[3]))
    output = output.transpose(1, 2, 0)
    output = np.clip(output, 0, 255).astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    
    output = cv2.resize(output, (w, h))
    return output

def apply_magic_mirror(frame, roi, x_min, y_min, x_max, y_max, mask):
    """Applies background blur while keeping the person sharp in the ROI."""
    roi_mask = mask[y_min:y_max, x_min:x_max]
    condition = np.stack((roi_mask,) * 3, axis=-1) > 0.1
    bg = cv2.GaussianBlur(roi, (51, 51), 0)
    return np.where(condition, roi, bg)

def apply_bw_style(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def apply_cartoon_style(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
    color = cv2.bilateralFilter(frame, 9, 300, 300)
    return cv2.bitwise_and(color, color, mask=edges)

def apply_sketch_bw_style(frame):
    gray, _ = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
def apply_sketch_color_style(frame):
    _, color = cv2.pencilSketch(frame, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
    return color

def apply_watercolor_style(frame):
    return cv2.stylization(frame, sigma_s=60, sigma_r=0.6)

def apply_sepia_style(frame):
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    sepia = cv2.transform(frame, kernel)
    return np.clip(sepia, 0, 255).astype(np.uint8)

def apply_invert_style(frame):
    return cv2.bitwise_not(frame)

def apply_pixel_style(frame):
    h, w = frame.shape[:2]
    # Resize down and then back up without interpolation
    temp = cv2.resize(frame, (w // 16, h // 16), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(temp, (w, h), interpolation=cv2.INTER_NEAREST)

def apply_thermal_style(frame):
    # Convert to grayscale first for a better heatmap effect, or apply directly
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

def draw_neon_frame(frame, x1, y1, x2, y2, color=(255, 105, 180)):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 6)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    length = 20
    thickness = 4
    cv2.line(frame, (x1, y1), (x1 + length, y1), (255, 255, 255), thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + length), (255, 255, 255), thickness)
    cv2.line(frame, (x2, y1), (x2 - length, y1), (255, 255, 255), thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + length), (255, 255, 255), thickness)
    cv2.line(frame, (x1, y2), (x1 + length, y2), (255, 255, 255), thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - length), (255, 255, 255), thickness)
    cv2.line(frame, (x2, y2), (x2 - length, y2), (255, 255, 255), thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - length), (255, 255, 255), thickness)

def is_pinched(hand_landmarks):
    thumb = hand_landmarks[4]
    index = hand_landmarks[8]
    distance = math.sqrt((thumb.x - index.x)**2 + (thumb.y - index.y)**2)
    return distance < 0.05

def get_bounding_box(hand_landmarks_list, frame_w, frame_h):
    points = []
    for hand_landmarks in hand_landmarks_list:
        thumb = hand_landmarks[4]
        index = hand_landmarks[8]
        points.append((int(thumb.x * frame_w), int(thumb.y * frame_h)))
        points.append((int(index.x * frame_w), int(index.y * frame_h)))
        
    if not points:
        return None
        
    points = np.array(points)
    x_min, y_min = np.min(points, axis=0)
    x_max, y_max = np.max(points, axis=0)
    
    padding = 30
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(frame_w, x_max + padding)
    y_max = min(frame_h, y_max + padding)
    
    return (x_min, y_min, x_max, y_max)

def load_onnx_model(model_path):
    if not os.path.exists(model_path):
        return None
    net = cv2.dnn.readNetFromONNX(model_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net

def main():
    parser = argparse.ArgumentParser(description="AR Style Transfer in Hand Frame")
    parser.add_argument("--video", type=str, default="0", help="Path to video file or 0 for webcam")
    args = parser.parse_args()

    if not os.path.exists("screenshots"):
        os.makedirs("screenshots")

    print("Loading ONNX style models...")
    nets = {
        STYLE_CANDY: load_onnx_model("models/candy.onnx"),
        STYLE_MOSAIC: load_onnx_model("models/mosaic.onnx"),
        STYLE_UDNIE: load_onnx_model("models/udnie.onnx"),
        STYLE_RAIN_PRINCESS: load_onnx_model("models/rain_princess.onnx"),
        STYLE_POINTILISM: load_onnx_model("models/pointilism.onnx"),
    }

    print("Loading MediaPipe Models...")
    base_options_hands = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
    options_hands = vision.HandLandmarkerOptions(base_options=base_options_hands,
                                           num_hands=2,
                                           min_hand_detection_confidence=0.5,
                                           min_hand_presence_confidence=0.5,
                                           min_tracking_confidence=0.5)
    detector = vision.HandLandmarker.create_from_options(options_hands)

    base_options_seg = python.BaseOptions(model_asset_path='models/selfie_segmenter.tflite')
    options_seg = vision.ImageSegmenterOptions(base_options=base_options_seg,
                                               output_category_mask=True)
    segmenter = vision.ImageSegmenter.create_from_options(options_seg)

    video_source = 0 if args.video == "0" else args.video
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print("Error: Could not open video source.")
        return

    print("Starting video processing... Press 'q' to quit.")
    
    current_style = STYLE_CANDY
    cooldown = 0
    style_names = {
        STYLE_CANDY: "Seker (Candy)",
        STYLE_MOSAIC: "Yagli Boya (Mosaic)",
        STYLE_UDNIE: "Sanatsal (Udnie)",
        STYLE_RAIN_PRINCESS: "Yagmur Prensesi (Rain Princess)",
        STYLE_POINTILISM: "Noktalicilik (Pointilism)",
        STYLE_MAGIC_MIRROR: "Sihirli Ayna (Magic Mirror)",
        STYLE_BW: "Siyah Beyaz (B&W)",
        STYLE_CARTOON: "Oyun Karakteri (Cartoon)",
        STYLE_SKETCH_BW: "Kara Kalem (B&W Sketch)",
        STYLE_SKETCH_COLOR: "Renkli Kalem (Color Sketch)",
        STYLE_WATERCOLOR: "Sulu Boya (Watercolor)",
        STYLE_SEPIA: "Sepya (Sepia)",
        STYLE_INVERT: "Negatif (Invert)",
        STYLE_PIXEL: "Pikselli (Minecraft)",
        STYLE_THERMAL: "Termal Kamera (Thermal)"
    }
    
    style_colors = {
        STYLE_CANDY: (255, 105, 180), STYLE_MOSAIC: (0, 165, 255), STYLE_UDNIE: (255, 255, 0),
        STYLE_RAIN_PRINCESS: (0, 200, 255), STYLE_POINTILISM: (128, 0, 128),
        STYLE_MAGIC_MIRROR: (255, 0, 255), STYLE_BW: (200, 200, 200), STYLE_CARTOON: (0, 255, 0),
        STYLE_SKETCH_BW: (150, 150, 150), STYLE_SKETCH_COLOR: (255, 200, 100),
        STYLE_WATERCOLOR: (0, 100, 255), STYLE_SEPIA: (100, 200, 255), STYLE_INVERT: (0, 0, 255),
        STYLE_PIXEL: (0, 255, 255), STYLE_THERMAL: (0, 0, 255)
    }
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if video_source == 0:
            frame = cv2.flip(frame, 1)
            
        h, w = frame.shape[:2]
        
        if cooldown > 0:
            cooldown -= 1
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        detection_result = detector.detect(mp_image)
        
        segmentation_mask = None
        if current_style == STYLE_MAGIC_MIRROR:
            seg_result = segmenter.segment(mp_image)
            segmentation_mask = seg_result.category_mask.numpy_view()

        has_drawn_frame = False
        
        if detection_result.hand_landmarks:
            if cooldown == 0:
                if len(detection_result.hand_landmarks) == 2:
                    if is_pinched(detection_result.hand_landmarks[0]) and is_pinched(detection_result.hand_landmarks[1]):
                        current_style = (current_style + 1) % NUM_STYLES
                        cooldown = 30
                        print(f"Style changed to: {style_names[current_style]}")
            
            if len(detection_result.hand_landmarks) >= 1:
                bbox = get_bounding_box(detection_result.hand_landmarks, w, h)
                
                if bbox:
                    x_min, y_min, x_max, y_max = bbox
                    
                    if (x_max - x_min > 50) and (y_max - y_min > 50):
                        roi = frame[y_min:y_max, x_min:x_max]
                        has_drawn_frame = True
                        
                        try:
                            if current_style in [STYLE_CANDY, STYLE_MOSAIC, STYLE_UDNIE, STYLE_RAIN_PRINCESS, STYLE_POINTILISM]:
                                net = nets[current_style]
                                if net: stylized_roi = apply_onnx_style(roi, net)
                                else: stylized_roi = roi
                            elif current_style == STYLE_MAGIC_MIRROR and segmentation_mask is not None:
                                stylized_roi = apply_magic_mirror(frame, roi, x_min, y_min, x_max, y_max, segmentation_mask)
                            elif current_style == STYLE_BW: stylized_roi = apply_bw_style(roi)
                            elif current_style == STYLE_CARTOON: stylized_roi = apply_cartoon_style(roi)
                            elif current_style == STYLE_SKETCH_BW: stylized_roi = apply_sketch_bw_style(roi)
                            elif current_style == STYLE_SKETCH_COLOR: stylized_roi = apply_sketch_color_style(roi)
                            elif current_style == STYLE_WATERCOLOR: stylized_roi = apply_watercolor_style(roi)
                            elif current_style == STYLE_SEPIA: stylized_roi = apply_sepia_style(roi)
                            elif current_style == STYLE_INVERT: stylized_roi = apply_invert_style(roi)
                            elif current_style == STYLE_PIXEL: stylized_roi = apply_pixel_style(roi)
                            elif current_style == STYLE_THERMAL: stylized_roi = apply_thermal_style(roi)
                            else: stylized_roi = roi
                                
                            frame[y_min:y_max, x_min:x_max] = stylized_roi
                        except Exception as e:
                            pass
                        
                        draw_neon_frame(frame, x_min, y_min, x_max, y_max, style_colors[current_style])
                        cv2.putText(frame, style_names[current_style], (x_min, max(20, y_min - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, style_colors[current_style], 2)

        cv2.imshow('Magic Frame - AR Style Transfer', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
