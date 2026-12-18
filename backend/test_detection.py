import cv2
from detection import detect_people

image = cv2.imread("test_person.png")

if image is None:
    print("Image not found!")
else:
    annotated_frame, detections = detect_people(image)

    print("Detection results:")
    for person in detections:
        print(person)

    cv2.imshow("ShadowSense - YOLO Detection", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()