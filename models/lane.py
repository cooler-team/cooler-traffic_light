import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import supervision as sv
from numpy.typing import NDArray

import env
from utils import get_color


@dataclass
class Lane:
    source: int | str
    """
    The input source. Either an integer (device index) or str (file name)
    """

    bbox: NDArray
    """
    The bounding box to detect.
    
    16:9
    
    [[0, 0], [1920, 0], [1920, 1080], [0, 1080]]
    
    [[0, 0], [1280, 0], [1280, 720], [0, 720]]
    
    [[0, 0], [640, 0], [640, 480], [0, 480]]
    
    Others
    
    [[100, 600], [1100, 600], [900, 300], [300, 300]])
    """

    group: int | None = None
    """
    What group id this lane belongs to. This enables a lane to have multiple input sources or combine lanes timer together
    """

    max_wait_time: int = 60
    base_wait_time: int = 40
    min_wait_time: int = 20
    idle_multiplier: float = 5.0
    
    low_threshold: int = 3
    moderate_threshold: int = 10
    high_threshold: int = 20
    critical_threshold: int = 30

    last_updated: float = field(default=0, init=False)

    @property
    def count(self) -> int:
        """
        Get all object counts in this lane.
        """
        return self.zone.current_count

    def __post_init__(self) -> None:
        """
        Initializes cv stuff
        """
        self.cap = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            print(f"Warning: Could not open camera {self.source}")
            self.stopped = True
            return

        # Check actual resolution
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Lane {self.source}: Opened successfully at {width}x{height}")

        self.model = env.MODEL

        # Supervision tools
        self.tracker = sv.ByteTrack()
        self.zone = sv.PolygonZone(polygon=self.bbox)
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.zone_annotator = sv.PolygonZoneAnnotator(
            zone=self.zone, color=get_color(self.group)
        )

        # Put the camera input reading to a separate thread
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        print(f"Source {self.source} (GROUP: {self.group}) Started")
        return self

    def update(self):
        """
        Continuously read the input (does not detect)
        """
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                continue
            with self.lock:
                self.frame = frame

    def process_and_get_frame(self):
        """
        Actually detect whats inside the captured frame
        """
        with self.lock:
            if self.frame is None:
                return None
            frame = self.frame.copy()

        # Inference
        results = self.model(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = detections[np.isin(
            detections.class_id, env.VEHICLE_CLASS_IDS)]
        detections = self.tracker.update_with_detections(detections)

        # Zone Logic
        self.zone.trigger(detections=detections)

        # Annotate
        labels = [
            f"#{tid} {self.model.model.names[cid]}"
            for tid, cid in zip(detections.tracker_id, detections.class_id)
        ]
        frame = self.box_annotator.annotate(scene=frame, detections=detections)
        frame = self.label_annotator.annotate(
            scene=frame, detections=detections, labels=labels
        )
        frame = self.zone_annotator.annotate(scene=frame)
        self.last_updated = time.time()

        # Add a text overlay for source ID
        cv2.putText(
            frame,
            f"Source: {self.source} | Group: {self.group} | Count: {self.zone.current_count}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        return frame

    def stop(self):
        self.stopped = True
        self.cap.release()
