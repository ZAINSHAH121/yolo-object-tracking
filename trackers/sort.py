import numpy as np
from filterpy.kalman import KalmanFilter

def linear_assignment(cost_matrix):
    try:
        import lap
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[i, j] for i, j in enumerate(x) if j >= 0])
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))

def iou(bb_test, bb_gt):
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    o = wh / ((bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
              + (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1]) - wh)
    return o

class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        self.kf.F = np.array([[1, 0, 0, 0, 1, 0, 0],
                              [0, 1, 0, 0, 0, 1, 0],
                              [0, 0, 1, 0, 0, 0, 1],
                              [0, 0, 0, 1, 0, 0, 0],
                              [0, 0, 0, 0, 1, 0, 0],
                              [0, 0, 0, 0, 0, 1, 0],
                              [0, 0, 0, 0, 0, 0, 1]])

        self.kf.H = np.array([[1, 0, 0, 0, 0, 0, 0],
                              [0, 1, 0, 0, 0, 0, 0],
                              [0, 0, 1, 0, 0, 0, 0],
                              [0, 0, 0, 1, 0, 0, 0]])

        self.kf.R *= 0.01
        self.kf.P *= 10.
        self.kf.Q *= 0.01

        self.kf.x[:4] = bbox.reshape((4, 1))

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(bbox.reshape((4, 1)))

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0

        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0

        self.time_since_update += 1
        self.history.append(self.kf.x[:4])
        return self.history[-1]

    def get_state(self):
        return self.kf.x[:4].reshape((4,))
    

class Sort:
    def __init__(self, max_age=1, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold

        self.trackers = []
        self.frame_count = 0

    def update(self, dets=np.empty((0, 5))):

        self.frame_count += 1

        to_del = []
        ret = []

        for t in range(len(self.trackers)):
            pos = self.trackers[t].predict()
            if np.any(np.isnan(pos[0])):
                to_del.append(t)

        self.trackers = [t for i, t in enumerate(self.trackers) if i not in to_del]

        trks = np.zeros((len(self.trackers), 5))
        for t, trk in enumerate(self.trackers):
            pos = trk.get_state()
            trks[t][:4] = pos
            trks[t][4] = 0

        matched_indices, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.iou_threshold
        )

      
        if matched_indices.size == 0:
            matched_indices = np.empty((0, 2), dtype=int)
        elif matched_indices.ndim == 1:
            matched_indices = matched_indices.reshape(-1, 2)

        # Update matched trackers
        for m in matched_indices:
            det_idx, trk_idx = m[0], m[1]
            self.trackers[trk_idx].update(dets[det_idx][:4])

        for idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[idx][:4]))

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id])).reshape(1, -1))
            i -= 1

            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(ret) > 0:
            return np.concatenate(ret)

        return np.empty((0, 5))


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):

    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), []

    iou_matrix = np.zeros((len(detections), len(trackers)))

    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            iou_matrix[d, t] = iou(det[:4], trk[:4])

    matched_indices = linear_assignment(-iou_matrix)

    if matched_indices.size == 0:
        matched_indices = np.empty((0, 2), dtype=int)
    elif matched_indices.ndim == 1:
        matched_indices = matched_indices.reshape(-1, 2)

    unmatched_dets = []
    for d in range(len(detections)):
        if d not in matched_indices[:, 0]:
            unmatched_dets.append(d)

    unmatched_trks = []
    for t in range(len(trackers)):
        if t not in matched_indices[:, 1]:
            unmatched_trks.append(t)

    matches = []
    for m in matched_indices:
        det_idx, trk_idx = int(m[0]), int(m[1])
        if iou_matrix[det_idx, trk_idx] < iou_threshold:
            unmatched_dets.append(det_idx)
            unmatched_trks.append(trk_idx)
        else:
            matches.append([det_idx, trk_idx])

    return np.array(matches), np.array(unmatched_dets), np.array(unmatched_trks)
