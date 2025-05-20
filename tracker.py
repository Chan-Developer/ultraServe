import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

from ultralytics import YOLO

model = YOLO('models/yolo11n.pt')

results = model.track(
    source=0,
    save=True,
    show=True,
    tracker="bytetrack.yaml",
)

