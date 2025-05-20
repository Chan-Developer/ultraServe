import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    # model=YOLO('models/yolo11n.pt')
    model=YOLO(r"E:\pyPrj\ultralytics\runs\train\exp4\weights\last.pt")
    # model._new("yolo11n.yaml", task="detect", verbose=True)

    model.train(data=r'E:\pyPrj\ultralytics\data_person\people.yaml',
                epochs=10,
                batch=4,
                workers=0,
                device='0',
                optimizer='Adam',
                close_mosaic=10,
                resume=True,
                project='runs/train',
                name='exp',
                single_cls=False,
                cache=False,
                )
    
    model.val()
    
