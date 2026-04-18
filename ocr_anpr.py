"""
ANPR / License Plate Detection + OCR
Fully Updated Version
Supports:
- Images: jpg jpeg png bmp webp
- Videos: mp4 avi mov mkv

Features:
✔ Detect plate using YOLOv8
✔ OCR using EasyOCR
✔ Works on Indian number plates
✔ Shows detected plate text
✔ Supports image + video
✔ Saves output file
✔ GPU auto support
✔ No cv2.imshow errors
"""

import os
import re
import cv2
import torch
import numpy as np
from ultralytics import YOLO
import easyocr
from collections import defaultdict, deque

# ==========================================================
# CONFIG
# ==========================================================
MODEL_PATH = "saved_models/license_plate_best.pt"
INPUT_PATH = "ip.jpg"          # image or video
CONF_THRESH = 0.30

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv"]

# Indian Plate Examples:
# AP28BW9994
# GJ06AB1234
# MH12DE1433
PLATE_REGEX = r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"

# ==========================================================
# DEVICE
# ==========================================================
USE_GPU = torch.cuda.is_available()

print("GPU Available:", USE_GPU)

# ==========================================================
# LOAD MODEL
# ==========================================================
model = YOLO(MODEL_PATH)

reader = easyocr.Reader(
    ['en'],
    gpu=USE_GPU
)

plate_pattern = re.compile(PLATE_REGEX)

# ==========================================================
# TRACKING (FOR VIDEO)
# ==========================================================
plate_history = defaultdict(lambda: deque(maxlen=15))
plate_final = {}

# ==========================================================
# CLEAN OCR TEXT
# ==========================================================
def clean_text(text):
    text = text.upper()
    text = text.replace(" ", "")
    text = text.replace("-", "")
    text = text.replace(".", "")
    return text.strip()

# ==========================================================
# OCR
# ==========================================================
def recognize_plate(crop):

    if crop.size == 0:
        return ""

    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # sharpen
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        # threshold
        _, thresh = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # enlarge
        thresh = cv2.resize(
            thresh,
            None,
            fx=4,
            fy=4,
            interpolation=cv2.INTER_CUBIC
        )

        result = reader.readtext(
            thresh,
            detail=0,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        if result:
            raw = result[0]
            txt = clean_text(raw)

            print("OCR RAW:", raw)
            print("OCR CLEAN:", txt)

            # If exact Indian format
            if plate_pattern.match(txt):
                return txt

            # fallback generic
            if 6 <= len(txt) <= 12:
                return txt

    except Exception as e:
        print("OCR Error:", e)

    return ""

# ==========================================================
# BOX ID
# ==========================================================
def get_box_id(x1, y1, x2, y2):
    return f"{x1//20}_{y1//20}_{x2//20}_{y2//20}"

# ==========================================================
# STABLE TEXT FOR VIDEO
# ==========================================================
def get_stable_text(box_id, text):

    if text:
        plate_history[box_id].append(text)

    if plate_history[box_id]:
        best = max(
            set(plate_history[box_id]),
            key=plate_history[box_id].count
        )
        plate_final[box_id] = best

    return plate_final.get(box_id, "")

# ==========================================================
# DRAW TEXT BOX
# ==========================================================
def draw_label(img, text, x1, y1):

    if not text:
        return

    y = max(35, y1 - 10)

    # black shadow
    cv2.putText(
        img,
        text,
        (x1, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        5
    )

    # white text
    cv2.putText(
        img,
        text,
        (x1, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

# ==========================================================
# ANNOTATE FRAME
# ==========================================================
def annotate_frame(frame, is_video=False):

    results = model(frame, verbose=False)

    for r in results:
        for box in r.boxes:

            conf = float(box.conf[0])

            if conf < CONF_THRESH:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            crop = frame[y1:y2, x1:x2]

            text = recognize_plate(crop)

            # rectangle
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # image = direct text
            if not is_video:
                final_text = text

            # video = stable text
            else:
                box_id = get_box_id(x1, y1, x2, y2)
                final_text = get_stable_text(box_id, text)

            draw_label(frame, final_text, x1, y1)

    return frame

# ==========================================================
# IMAGE
# ==========================================================
def process_image(path):

    img = cv2.imread(path)

    if img is None:
        print("Cannot read image.")
        return

    output = annotate_frame(img, is_video=False)

    out = "output_result.jpg"
    cv2.imwrite(out, output)

    print("Saved:", out)

# ==========================================================
# VIDEO
# ==========================================================
def process_video(path):

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("Cannot open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(3))
    h = int(cap.get(4))

    out_file = "output_result.mp4"

    writer = cv2.VideoWriter(
        out_file,
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (w, h)
    )

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        output = annotate_frame(frame, is_video=True)

        writer.write(output)

    cap.release()
    writer.release()

    print("Saved:", out_file)

# ==========================================================
# MAIN
# ==========================================================
def main():

    ext = os.path.splitext(INPUT_PATH)[1].lower()

    if ext in IMAGE_EXTS:
        process_image(INPUT_PATH)

    elif ext in VIDEO_EXTS:
        process_video(INPUT_PATH)

    else:
        print("Unsupported file type")

# ==========================================================
# RUN
# ==========================================================
if __name__ == "__main__":
    main()

# """
# License Plate Detection + OCR
# Supports:
# - Images: .jpg .jpeg .png .bmp .webp
# - Videos: .mp4 .avi .mov .mkv

# Requirements:
# pip install ultralytics easyocr opencv-python numpy
# """

# import re
# import os
# import cv2
# import numpy as np
# from ultralytics import YOLO
# import easyocr
# from collections import defaultdict, deque

# # ==========================================================
# # CONFIG
# # ==========================================================
# MODEL_PATH = "saved_models/license_plate_best.pt"

# INPUT_PATH = "ip.jpg"      # image or video
# OUTPUT_PATH = "output_result.jpg"       # auto-adjusted later

# CONF_THRESH = 0.30
# OCR_LANG = ['en']
# USE_GPU = True

# # PLATE_REGEX = r"^[A-Z]{2}[0-9]{2}[A-Z]{2}[A-Z]{4}$"
# PLATE_REGEX = r"^[A-Z0-9]{6,12}$"

# IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
# VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv"]

# # ==========================================================
# # LOAD MODEL + OCR
# # ==========================================================
# model = YOLO(MODEL_PATH)
# reader = easyocr.Reader(OCR_LANG, gpu=USE_GPU)

# plate_pattern = re.compile(PLATE_REGEX)

# # ==========================================================
# # CORRECTION MAPS
# # ==========================================================
# mapping_num_to_alpha = {
#     "0": "O",
#     "1": "I",
#     "5": "S",
#     "8": "B"
# }

# mapping_alpha_to_num = {
#     "O": "0",
#     "I": "1",
#     "Z": "2",
#     "S": "5",
#     "B": "8"
# }

# # ==========================================================
# # OCR HELPERS
# # ==========================================================
# def correct_plate_format(text):
#     text = text.upper().replace(" ", "").strip()

#     if len(text) != 7:
#         return ""

#     corrected = []

#     for i, ch in enumerate(text):

#         # letters
#         if i < 2 or i >= 4:
#             if ch.isdigit():
#                 corrected.append(mapping_num_to_alpha.get(ch, ch))
#             elif ch.isalpha():
#                 corrected.append(ch)
#             else:
#                 return ""

#         # digits
#         else:
#             if ch.isalpha():
#                 corrected.append(mapping_alpha_to_num.get(ch, ch))
#             elif ch.isdigit():
#                 corrected.append(ch)
#             else:
#                 return ""

#     return "".join(corrected)


# def recognize_plate(plate_crop):

#     if plate_crop.size == 0:
#         return ""

#     try:
#         gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

#         _, thresh = cv2.threshold(
#             gray, 0, 255,
#             cv2.THRESH_BINARY + cv2.THRESH_OTSU
#         )

#         enlarged = cv2.resize(
#             thresh, None,
#             fx=2, fy=2,
#             interpolation=cv2.INTER_CUBIC
#         )

#         result = reader.readtext(
#             enlarged,
#             detail=0,
#             allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
#         )

#         print("OCR:", "".join(result))

#         if result:
#             txt = correct_plate_format(result[0])

#             if txt and plate_pattern.match(txt):
#                 return txt

#     except Exception as e:
#         print("OCR Error:", e)

#     return ""


# # ==========================================================
# # TRACKING
# # ==========================================================
# plate_history = defaultdict(lambda: deque(maxlen=10))
# plate_final = {}


# def get_box_id(x1, y1, x2, y2):
#     return f"{x1//10}_{y1//10}_{x2//10}_{y2//10}"


# def get_stable_plate(box_id, text):

#     if text:
#         plate_history[box_id].append(text)

#     if plate_history[box_id]:
#         stable = max(
#             set(plate_history[box_id]),
#             key=plate_history[box_id].count
#         )
#         plate_final[box_id] = stable

#     return plate_final.get(box_id, "")


# # ==========================================================
# # DRAW DETECTIONS
# # ==========================================================
# def annotate_frame(frame):

#     results = model(frame, verbose=False)

#     for r in results:
#         for box in r.boxes:

#             conf = float(box.conf.cpu().numpy()[0])

#             if conf < CONF_THRESH:
#                 continue

#             x1, y1, x2, y2 = map(
#                 int,
#                 box.xyxy.cpu().numpy()[0]
#             )

#             plate_crop = frame[y1:y2, x1:x2]

#             text = recognize_plate(plate_crop)

#             box_id = get_box_id(x1, y1, x2, y2)

#             stable_text = get_stable_plate(box_id, text)

#             # rectangle
#             cv2.rectangle(
#                 frame,
#                 (x1, y1),
#                 (x2, y2),
#                 (0, 255, 0),
#                 3
#             )

#             # label
#             if stable_text:
#                 cv2.putText(
#                     frame,
#                     stable_text,
#                     (x1, y1 - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     1,
#                     (0, 255, 0),
#                     2
#                 )

#     return frame


# # ==========================================================
# # IMAGE PROCESSING
# # ==========================================================
# def process_image(input_path, output_path):

#     img = cv2.imread(input_path)

#     if img is None:
#         print("Could not read image.")
#         return

#     output = annotate_frame(img)

#     cv2.imwrite(output_path, output)

#     # cv2.imshow("Result", output)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()

#     print("Saved:", output_path)


# # ==========================================================
# # VIDEO PROCESSING
# # ==========================================================
# def process_video(input_path, output_path):

#     cap = cv2.VideoCapture(input_path)

#     if not cap.isOpened():
#         print("Could not open video.")
#         return

#     fps = cap.get(cv2.CAP_PROP_FPS)
#     width = int(cap.get(3))
#     height = int(cap.get(4))

#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')

#     out = cv2.VideoWriter(
#         output_path,
#         fourcc,
#         fps,
#         (width, height)
#     )

#     while True:

#         ret, frame = cap.read()

#         if not ret:
#             break

#         output = annotate_frame(frame)

#         out.write(output)

#         # cv2.imshow("Video", output)

#         # if cv2.waitKey(1) & 0xFF == ord("q"):
#             # break

#     cap.release()
#     out.release()
#     cv2.destroyAllWindows()

#     print("Saved:", output_path)


# # ==========================================================
# # AUTO INPUT TYPE
# # ==========================================================
# def main():

#     ext = os.path.splitext(INPUT_PATH)[1].lower()

#     if ext in IMAGE_EXTS:
#         out = "output_result.jpg"
#         process_image(INPUT_PATH, out)

#     elif ext in VIDEO_EXTS:
#         out = "output_result.mp4"
#         process_video(INPUT_PATH, out)

#     else:
#         print("Unsupported file type:", ext)


# # ==========================================================
# # RUN
# # ==========================================================
# if __name__ == "__main__":
#     main()