import os
import shutil
import random

SOURCE_DIR = "dataset"
TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

CATEGORIES = ["violence", "non_violence"]
SPLIT_RATIO = 0.8

print("🔍 Starting video split...")

for category in CATEGORIES:
    source_path = os.path.join(SOURCE_DIR, category)

    print(f"\nChecking folder: {source_path}")

    if not os.path.exists(source_path):
        print("❌ Folder not found")
        continue

    videos = [v for v in os.listdir(source_path) if v.lower().endswith(".mp4")]

    print(f"Found {len(videos)} videos")

    if len(videos) == 0:
        print("⚠️ No videos to split")
        continue

    random.shuffle(videos)

    split_index = int(len(videos) * SPLIT_RATIO)
    train_videos = videos[:split_index]
    test_videos = videos[split_index:]

    train_path = os.path.join(TRAIN_DIR, category)
    test_path = os.path.join(TEST_DIR, category)

    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    for v in train_videos:
        shutil.copy(os.path.join(source_path, v),
                    os.path.join(train_path, v))

    for v in test_videos:
        shutil.copy(os.path.join(source_path, v),
                    os.path.join(test_path, v))

    print(f"✅ {category}: {len(train_videos)} train, {len(test_videos)} test")

print("\n🎉 Video dataset split completed")
