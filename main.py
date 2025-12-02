from utils.video import VideoProcessor
from core.pipeline import Pipeline

if __name__ == "__main__":
    vp = VideoProcessor(
        save_csv="tracking_output.csv",
        save_video="tracked_output.mp4",
        show_window=True
    )
    vp.pipeline = vp.pipeline = Pipeline(ocr_engine="trocr")

    vp.run("D:\yolo-object-tracking\License Plate Detection Test.mp4", conf=0.1)
