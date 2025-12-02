from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch
import cv2

class TrOCR:
    def __init__(self, model_name="microsoft/trocr-base-printed"):
        print("[OCR] Loading TrOCR:", model_name)
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)

    def read_plate(self, image):
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        inputs = self.processor(images=img_rgb, return_tensors="pt")
        outputs = self.model.generate(**inputs)
        text = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]

        print("[OCR] TrOCR read:", text)
        return text
