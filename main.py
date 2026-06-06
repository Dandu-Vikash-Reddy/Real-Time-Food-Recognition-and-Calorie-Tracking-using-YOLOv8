import cv2
from ultralytics import YOLO

# YOLO model
model = YOLO("yolov8n.pt")

# Calorie dictionary
CALORIES = {
    "apple":95,
    "banana":105,
    "orange":62,
    "carrot":41,
    "broccoli":50,
    "tomato":18,
    "pizza":285,
    "burger":295,
    "sandwich":250
}

total_calories = 0
detected_items = set()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.5)

    for r in results:
        for box in r.boxes:

            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            if label in CALORIES:

                x1,y1,x2,y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                kcal = CALORIES[label]

                cv2.putText(frame,
                            f"{label} : {kcal} kcal",
                            (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,(0,255,0),2)

                if label not in detected_items:
                    total_calories += kcal
                    detected_items.add(label)

    cv2.putText(frame,
                f"Total Calories : {total_calories} kcal",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,(0,0,255),3)

    cv2.imshow("Food Calorie Detection",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()