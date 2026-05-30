from ultralytics import YOLO
import cv2
import os
import time
from datetime import datetime
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# ==========================
# LOAD MODEL
# ==========================
model = YOLO("C:\\Users\\singh\\OneDrive\\Desktop\\FirenSmoke\\runs\\fire_smoke_detection\\cpu_optimized_v3\\weights\\best.pt")

# Create folders
os.makedirs("outputs/images", exist_ok=True)
os.makedirs("outputs/videos", exist_ok=True)
os.makedirs("outputs/alerts", exist_ok=True)

CONFIDENCE_THRESHOLD = 0.50
ALERT_THRESHOLD = 0.80


# ==========================
# ALERT FUNCTION
# ==========================
def save_alert(frame):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"outputs/alerts/fire_{timestamp}.jpg"

    cv2.imwrite(filename, frame)

    print(f"[ALERT SAVED] {filename}")


def select_file(file_types):

    root = Tk()
    root.withdraw()  # Hide main Tk window

    file_path = askopenfilename(
        title="Select File",
        filetypes=file_types
    )

    root.destroy()

    return file_path

# ==========================
# PROCESS FRAME
# ==========================
def process_frame(frame):

    results = model(frame, conf=CONFIDENCE_THRESHOLD)

    annotated_frame = results[0].plot()

    fire_detected = False

    for box in results[0].boxes:

        conf = float(box.conf[0])

        class_id = int(box.cls[0])

        class_name = model.names[class_id]

        if conf > ALERT_THRESHOLD:
            fire_detected = True

            print(
                f"[DETECTED] {class_name} "
                f"Confidence: {conf:.2f}"
            )

    if fire_detected:
        save_alert(frame)

    return annotated_frame


# ==========================
# IMAGE MODE
# ==========================
def image_detection():

    path = select_file([
        ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")
    ])

    if not path:
        print("No image selected.")
        return

    image = cv2.imread(path)

    if image is None:
        print("Unable to load image.")
        return

    result = process_frame(image)

    output_path = "outputs/images/result.jpg"

    cv2.imwrite(output_path, result)

    cv2.imshow("Image Detection", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(f"Saved: {output_path}")


# ==========================
# VIDEO MODE
# ==========================
def video_detection():

    path = select_file([
        ("Video Files", "*.mp4 *.avi *.mov *.mkv")
    ])

    if not path:
        print("No video selected.")
        return

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("Unable to open video.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    output_path = "outputs/videos/result.mp4"

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (width, height)
    )

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = process_frame(frame)

        writer.write(frame)

        cv2.imshow("Video Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    writer.release()

    cv2.destroyAllWindows()

    print(f"Saved: {output_path}")


# ==========================
# LIVE STREAM
# ==========================
def stream_detection(source):

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Unable to connect.")
        return

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        start = time.time()

        frame = process_frame(frame)

        fps = 1 / (time.time() - start)

        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Live Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==========================
# MAIN MENU
# ==========================
def main():

    while True:

        print("\n==========================")
        print(" FIRE & SMOKE DETECTION")
        print("==========================")
        print("1. Image")
        print("2. Video")
        print("3. Webcam")
        print("4. CCTV RTSP")
        print("5. Exit")

        choice = input("\nChoose option: ")

        if choice == "1":
            image_detection()

        elif choice == "2":
            video_detection()

        elif choice == "3":
            stream_detection(0)

        elif choice == "4":

            rtsp = input("Enter RTSP URL: ")

            stream_detection(rtsp)

        elif choice == "5":
            break

        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()