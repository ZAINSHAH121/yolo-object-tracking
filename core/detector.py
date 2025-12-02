from ultralytics import YOLO

class Detector:
    def __init__(self, model_path="models/yolov8n.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame, conf=0.4, class_id=2):
        results = self.model(frame, conf=conf, verbose=False)[0]
        detections = []

        for box in results.boxes:
            cls = int(box.cls[0].item())
            if cls != class_id:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            score = float(box.conf[0])
            if score >= conf:
                detections.append([x1, y1, x2, y2, score])
        return detections
