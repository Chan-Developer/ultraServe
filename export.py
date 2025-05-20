from ultralytics import YOLO
if __name__ == "__main__":
    model = YOLO("./models/yolo11n-seg.pt")
    model.export(format="engine",  # 导出格式
                 imgsz=640,       # 输入图片大小
                 keras=False,     # 是否导出keras模型
                 optimize=False,  # 是否优化模型
                 half=False,      # 是否使用半精度，FP16
                 int8=False,      # 是否使用int8量化
                 dynamic=False,   # 是否使用动态模型
                 simplify=True,  # 是否简化模型
                 opset=None,     # 指定onnx的opset版本
                 workspace=4.0,  # 指定workspace大小,为TensorRT的优化设置最大workspace大小
                 nms=False,      # 是否使用nms(非极大值抑制)
                 batch=1,        # 指定batch大小
                 device="0")     # 指定设备

