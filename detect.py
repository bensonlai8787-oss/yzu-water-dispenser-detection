from ultralytics import YOLO

def main():
    model = YOLO(r"C:\Users\user\yzu-water-dispenser-detection\runs\detect\train\weights\best.pt")

    model.predict(
        source=0,
        show=True,
        conf=0.25
    )

if __name__ == "__main__":
    main()