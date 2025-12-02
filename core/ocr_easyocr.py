import cv2
import easyocr

class OCR:
    def __init__(self, gpu=False):
        self.reader = easyocr.Reader(['en'], gpu=gpu)

    def read_plate(self, image):
        try:
            if image is None or image.size == 0:
                return ""

            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            result = self.reader.readtext(img_rgb, detail=0)

            if len(result) == 0:
                return ""

            return ''.join(result).strip()

        except Exception as e:
            print("OCR error:", e)
            return ""
