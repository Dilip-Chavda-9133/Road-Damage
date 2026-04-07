from ultralytics import YOLO
import multiprocessing

# def main():
#     model = YOLO("yolov8n.pt")
#     model.train(data ="dataset/data.yaml", epochs=25, workers=0, device="cpu")

# if __name__ == "__main__":
#     multiprocessing.freeze_support()
#     main()


model = YOLO("runs/detect/train2/weights/best.pt")
result = model(["Road_Damage1.jpg","Road1.jpg", "Road2.jpg", "Road3.jpg", "Road4.jpg", "Road5.jpg", "Road6.jpg", "Road7.jpg", "Road8.jpg"], show=True, save=True)