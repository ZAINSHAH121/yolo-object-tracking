import cv2
from core.ocr_easyocr import OCR as EasyOCRWrapper
from core.ocr_trocr import TrOCR as TrOCRWrapper

class OCRManager:
    def __init__(self, engine="easyocr", trocr_model_name="microsoft/trocr-base-printed", gpu=False):
        self.engine = engine.lower()
        if self.engine == "easyocr":
            self.ocr = EasyOCRWrapper(gpu=gpu)
        elif self.engine == "trocr":
            self.ocr = TrOCRWrapper(model_name=trocr_model_name)
        else:
            raise ValueError("Unsupported OCR engine. Choose 'easyocr' or 'trocr'")

    def read_plate(self, image):
        return self.ocr.read_plate(image)
