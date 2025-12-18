# ==============================
# IMPORTS
# ==============================
from flask import Flask, render_template, request, send_file
import tensorflow as tf
import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime

# ==============================
# FLASK APP
# ==============================
app = Flask(__name__)

# ==============================
# LOAD MODEL
# ==============================
model = tf.keras.models.load_model("model/violence_model.h5")

# ==============================
# SAVE RESULTS TO EXCEL
# ==============================
def save_to_excel(video_name, result, intervals):
    file_name = "violence_results.xlsx"

    rows = []
    date = datetime.now().strftime("%d-%m-%Y")
    time = datetime.now().strftime("%H:%M:%S")

    if intervals:
        for start, end in intervals:
            rows.append([video_name, result, start, end, date, time])
    else:
        rows.append([video_name, result, "-", "-", date, time])

    df_new = pd.DataFrame(rows, columns=[
        "Video Name",
        "Result",
        "Start Time (sec)",
        "End Time (sec)",
        "Date",
        "Time"
    ])

    if os.path.exists(file_name):
        df_old = pd.read_excel(file_name)
        df_final = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_final = df_new

    df_final.to_excel(file_name, index=False)

# ==============================
# PREDICT VIDEO
# ==============================
def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    violent_times = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame = cv2.resize(frame, (224, 224))
        frame = frame / 255.0
        frame = np.expand_dims(frame, axis=0)

        prediction = model.predict(frame, verbose=0)[0][0]

        if prediction > 0.5:
            violent_times.append(frame_idx / fps)

    cap.release()

    if not violent_times:
        return False, []

    intervals = []
    start = violent_times[0]
    prev = violent_times[0]

    for t in violent_times[1:]:
        if t - prev <= 1:
            prev = t
        else:
            intervals.append((round(start, 2), round(prev, 2)))
            start = t
            prev = t

    intervals.append((round(start, 2), round(prev, 2)))

    return True, intervals

# ==============================
# MAIN PAGE
# ==============================
@app.route("/", methods=["GET", "POST"])
def index():
    result = ""

    if request.method == "POST":
        video = request.files["video"]

        if video:
            video_path = "uploaded_video.mp4"
            video.save(video_path)

            is_violent, intervals = predict_video(video_path)

            if is_violent:
                result = "🚨 <b>Violence Detected</b><br><br>"
                result += "<b>Violence occurred at:</b><br>"
                for s, e in intervals:
                    result += f"⏱ {s} sec – {e} sec<br>"
                save_to_excel(video.filename, "Violence", intervals)
            else:
                result = "✅ <b>No Violence Detected</b>"
                save_to_excel(video.filename, "No Violence", [])

    return render_template("index.html", result=result)

# ==============================
# DOWNLOAD EXCEL
# ==============================
@app.route("/download")
def download_excel():
    file_path = "violence_results.xlsx"
    if os.path.exists(file_path):
        return send_file(file_path, as_attachment=True)
    else:
        return "No Excel file found", 404

# ==============================
# RUN APP
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
