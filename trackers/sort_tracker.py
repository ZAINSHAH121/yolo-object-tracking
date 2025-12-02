import numpy as np
from trackers.sort import Sort
class SortTracker:
    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        self.tracker = Sort(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold
        )

    def update(self, detections):
        if len(detections) == 0:
            dets = np.empty((0, 5))
        else:
            dets = np.array(detections)

        tracked = self.tracker.update(dets)

        output = []
        for x1, y1, x2, y2, track_id in tracked:
            output.append({
                "track_id": int(track_id),
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            })

        return output
