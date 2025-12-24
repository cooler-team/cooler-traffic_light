from ultralytics.models import YOLO


# How often should it detect objects
DETECT_INTERVAL: float = 1.0

# How often should it updates the timer values based on detected objects
UPDATE_INTERVAL: float = 0.5

# The id to count as valid objects
VEHICLE_CLASS_IDS: list[int] = [2, 3, 5, 7]
# The model to use
MODEL: YOLO = YOLO("yolov8m.pt")

# Wether to show the video frames or not
SHOW_PREVIEW: bool = True

# Valid object confidence 
CONFIDENCE_THRESHOLD: float = 0.5
