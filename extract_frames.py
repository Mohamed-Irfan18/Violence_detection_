import cv2
import os

MAX_FRAMES = 30
IMG_SIZE = 224

def extract(input_dir, output_dir):
    categories = ["violence", "non_violence"]

    for category in categories:
        in_path = os.path.join(input_dir, category)
        out_path = os.path.join(output_dir, category)

        os.makedirs(out_path, exist_ok=True)

        for video in os.listdir(in_path):
            if not video.lower().endswith(".mp4"):
                continue

            cap = cv2.VideoCapture(os.path.join(in_path, video))
            count = 0

            while cap.isOpened() and count < MAX_FRAMES:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
                name = f"{video}_{count}.jpg"
                cv2.imwrite(os.path.join(out_path, name), frame)
                count += 1

            cap.release()
            print(f"{category} | {video} → {count} frames")

# TRAIN frames
extract("dataset/train", "frames/train")

# TEST frames
extract("dataset/test", "frames/test")

print("✅ Train & Test frames extracted successfully")
