import ultralytics
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("/home/igs/CompactObjective/models/yolo/uav.pt")

    results = model.predict(source="./pics/fold_0/515.jpg", 
    save=True, device="cuda:0")
    print(model.model)