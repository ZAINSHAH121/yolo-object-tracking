from trackers.sort_tracker import SortTracker

class Tracker:
    def __init__(self):
        self.tracker = SortTracker()

    def update(self, detections):
        return self.tracker.update(detections)
