from roboflow import Roboflow
from ultralytics.models import YOLO

rf = Roboflow(api_key="...")
project = rf.workspace("object-detection-dp5wa").project("yolo-v8-indian-roads-dataset")
dataset = project.version(1).download("yolov8")

model = YOLO("yolov8m.pt")

results = model.train(
    data=f"{dataset.location}/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    patience=15,
    save=True,
    project="traffic_model",
    name="indian_roads",

    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,

    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
)

# Step 3: Validate
metrics = model.val()
print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")

# Step 4: Export for deployment
model.export(format="pt")
print(f"Model saved to: traffic_model/indian_roads/weights/best.pt")
