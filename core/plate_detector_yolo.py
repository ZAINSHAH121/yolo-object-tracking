from ultralytics import YOLO

class PlateDetectorYOLO:
    def __init__(self, model_path="models/best.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame, conf=0.3, imgsz=640):
        results = self.model(frame, conf=conf, verbose=False, imgsz=imgsz)[0]
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            score = float(box.conf[0]) if hasattr(box.conf, '__getitem__') else float(box.conf)
            if score >= conf:
                detections.append([x1, y1, x2, y2, score])
        return detections

    @staticmethod
    def license_compile_format(text):
        text = ''.join(filter(str.isalnum, text))
        return text[:7] if text else ""
