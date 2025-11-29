from deep_sort_realtime.deepsort_tracker import DeepSort

class Tracker:
    def __init__(self):
        self.tracker = DeepSort(max_age=30)

    def update_tracks(self, detections, frame):
        bboxes = [[*det[:4], det[4]] for det in detections]  # format for DeepSORT
        tracks = self.tracker.update_tracks(bboxes, frame=frame)
        return tracks
