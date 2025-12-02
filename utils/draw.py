import cv2

def draw_box(frame, bbox, track_id=None, box_color=(0, 255, 0)):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
    if track_id is not None:
        cv2.putText(frame, str(track_id), (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
    return frame
