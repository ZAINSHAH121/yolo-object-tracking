from core.ocr_manager import OCRManager
from core.detector import Detector
from core.plate_detector_yolo import PlateDetectorYOLO
from trackers.sort import Sort
import cv2
import numpy as np

class Pipeline:
    def __init__(self, car_model_path="models/yolov8n.pt",
                 plate_model_path="models/best.pt",
                 ocr_engine="easyocr"):
        self.car_detector = Detector(model_path=car_model_path)
        self.plate_detector = PlateDetectorYOLO(model_path=plate_model_path)
        self.ocr = OCRManager(engine=ocr_engine)
        self.tracker = Sort(max_age=30, min_hits=1, iou_threshold=0.3)

    def process_frame(self, frame, conf=0.4):
        tracked_objs = []

        car_dets = self.car_detector.detect(frame, conf=conf)
        car_dets_np = np.array(car_dets) if car_dets else np.empty((0,5))
        tracked_cars = self.tracker.update(car_dets_np)

        for obj in tracked_cars:
            x1, y1, x2, y2, track_id = map(int, obj)
            car_img = frame[y1:y2, x1:x2]
            plate_text = ""

            if car_img.size > 0:
                plate_dets = self.plate_detector.detect(car_img, conf=0.3)
                if plate_dets:
                    px1, py1, px2, py2, _ = map(int, plate_dets[0])
                    plate_crop = car_img[py1:py2, px1:px2]

                    cv2.rectangle(frame, (x1+px1, y1+py1), (x1+px2, y1+py2), (0,0,255), 2)

                    # OCR
                    if plate_crop.size > 0:
                        text = self.ocr.read_plate(plate_crop)
                        plate_text = PlateDetectorYOLO.license_compile_format(text)

                        cv2.putText(frame, plate_text if plate_text else "",
                                    (x1+px1, y1+py1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID:{track_id}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            tracked_objs.append({
                "track_id": track_id,
                "bbox": [x1, y1, x2, y2],
                "plate_text": plate_text
            })

        return frame, tracked_objs
