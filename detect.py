from ultralytics import YOLO

if __name__ == "__main__":

    # Load a model
    # model = YOLO(model="models/yolo11n.pt")
    # model.predict(
    #     source=r"./ultralytics/assets/bus.jpg",
    #     save=True,
    #     show=True,
    # )
    model = YOLO('models/yolo11n-seg.pt')
    results = model.predict(
        source="./ultralytics/assets/bus.jpg",
        save=True,
        show=True,
        conf=0.4, # 置信度
    )

    onnx_model = model.export(format="onnx",dynamic=True,opset=12) # 导出onnx模型
    onnx_model.save("models/yolo11n-seg.onnx")
