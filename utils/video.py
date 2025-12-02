import cv2
import csv
import time
import os
from core.pipeline import Pipeline

class VideoProcessor:
    def __init__(self, save_csv="tracking_output.csv", save_video="tracked_output.mp4", show_window=True):
        self.pipeline = Pipeline()
        self.save_csv = save_csv
        self.save_video = save_video
        self.show_window = show_window
        self.unique_ids = set()  

    def run(self, video_path, conf=0.4):
        print(f"[INFO] Starting. Saving CSV -> {self.save_csv}  Video -> {self.save_video}")

        if os.path.exists(self.save_csv):
            os.remove(self.save_csv)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("[ERROR] Cannot open video")
            return

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(self.save_video, fourcc, fps, (width, height))

        csv_file = open(self.save_csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["timestamp", "track_id", "bbox", "plate_text"])

        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            processed_frame, tracked = self.pipeline.process_frame(frame, conf)

            out.write(processed_frame)

            timestamp = round(time.time() - start_time, 2)
            for obj in tracked:
                track_id = obj["track_id"]
                if track_id in self.unique_ids:
                    continue
                self.unique_ids.add(track_id)
                csv_writer.writerow([
                    timestamp,
                    track_id,
                    obj.get("bbox", ""),
                    obj.get("plate_text", "")
                ])

            if self.show_window:
                cv2.imshow("Tracking", processed_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        cap.release()
        out.release()
        csv_file.close()
        if self.show_window:
            cv2.destroyAllWindows()
        print("[INFO] Processing complete.")
