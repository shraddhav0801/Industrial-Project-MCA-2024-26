# =========================================================
# FACE AI - MODERN ATTENDANCE SYSTEM
# =========================================================

import cv2
import face_recognition
import pickle
import numpy as np
from datetime import datetime
import math
import os

# =========================================================
# CAMERA
# =========================================================
cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)

# =========================================================
# LOAD ENCODE FILE
# =========================================================
print("Loading Encode File...")

with open("EncodeFile.p", "rb") as file:
    encodeListKnownWithIds = pickle.load(file)

encodeListKnown, studentIds = encodeListKnownWithIds

print("Encode File Loaded")

# =========================================================
# COLORS
# =========================================================
BG = (8, 8, 12)
PANEL = (18, 18, 26)
CARD = (28, 28, 38)

WHITE = (245, 245, 245)
GRAY = (140, 140, 160)

CYAN = (255, 200, 0)
GREEN = (80, 255, 120)
RED = (80, 80, 255)
ORANGE = (0, 180, 255)

DARK = (15, 15, 20)

# =========================================================
# VARIABLES
# =========================================================
status_message = "WAITING FOR FACE"
status_color = CYAN

frame_counter = 0

# =========================================================
# WINDOW
# =========================================================
cv2.namedWindow(
    "Face Attendance System",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Face Attendance System",
    1400,
    800
)

# =========================================================
# ATTENDANCE FUNCTION
# =========================================================
def markAttendance(name):

    current_name = str(name).strip()

    if not os.path.exists("Attendance.csv"):
        open("Attendance.csv", "w").close()

    markedNames = []

    with open("Attendance.csv", "r") as f:
        dataList = f.readlines()

        for line in dataList:
            line = line.strip()
            if line == "":
                continue

            entry = line.split(",")
            markedNames.append(entry[0].strip())

    if current_name not in markedNames:

        now = datetime.now()

        with open("Attendance.csv", "a") as f:

            if len(markedNames) > 0:
                f.write("\n")

            f.write(
                f"{current_name},{now.strftime('%H:%M:%S')},{now.strftime('%d/%m/%Y')}"
            )

        return "ATTENDANCE MARKED"

    else:
        return "ATTENDANCE MARKED"


# =========================================================
# MAIN LOOP
# =========================================================
while True:

    success, img = cap.read()

    if not success:
        break

    frame_counter += 1

    imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    faceCurrentFrame = face_recognition.face_locations(imgSmall)

    encodeCurrentFrame = face_recognition.face_encodings(
        imgSmall,
        faceCurrentFrame
    )

    ui = np.full((720, 1280, 3), BG, dtype=np.uint8)

    cv2.rectangle(ui, (0, 0), (1280, 55), PANEL, -1)

    cv2.putText(ui, "FACE", (35, 35),
                cv2.FONT_HERSHEY_DUPLEX, 1, WHITE, 2)

    cv2.putText(ui, "Real-Time Attendance Recognition",
                (185, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GRAY, 1)

    CAM_X1, CAM_Y1 = 20, 55
    CAM_X2, CAM_Y2 = 860, 700

    panel_w = CAM_X2 - CAM_X1
    panel_h = CAM_Y2 - CAM_Y1

    frame_h, frame_w = img.shape[:2]

    panel_ratio = panel_w / panel_h
    frame_ratio = frame_w / frame_h

    if frame_ratio > panel_ratio:
        new_w = int(frame_h * panel_ratio)
        start_x = (frame_w - new_w) // 2
        cropped = img[:, start_x:start_x + new_w]
        start_y = 0
    else:
        new_h = int(frame_w / panel_ratio)
        start_y = (frame_h - new_h) // 2
        cropped = img[start_y:start_y + new_h, :]
        start_x = 0

    cameraFrame = cv2.resize(cropped, (panel_w, panel_h))

    ui[CAM_Y1:CAM_Y2, CAM_X1:CAM_X2] = cameraFrame

    scan_y = CAM_Y1 + ((frame_counter * 5) % panel_h)

    cv2.line(ui, (CAM_X1, scan_y), (CAM_X2, scan_y), CYAN, 1)

    detected = False

    recentAttendance = []

    try:
        with open("Attendance.csv", "r") as f:
            data = f.readlines()

            for line in data[-5:]:
                entry = line.split(',')
                if len(entry) > 0:
                    recentAttendance.append(entry[0])
    except:
        pass

    for encodeFace, faceLoc in zip(encodeCurrentFrame, faceCurrentFrame):

        matches = face_recognition.compare_faces(
            encodeListKnown,
            encodeFace
        )

        faceDistance = face_recognition.face_distance(
            encodeListKnown,
            encodeFace
        )

        matchIndex = np.argmin(faceDistance)

        y1, x2, y2, x1 = faceLoc

        x1 *= 4
        x2 *= 4
        y1 *= 4
        y2 *= 4

        x1 -= start_x
        x2 -= start_x
        y1 -= start_y
        y2 -= start_y

        scale_x = panel_w / cropped.shape[1]
        scale_y = panel_h / cropped.shape[0]

        x1 = int(x1 * scale_x) + CAM_X1
        x2 = int(x2 * scale_x) + CAM_X1
        y1 = int(y1 * scale_y) + CAM_Y1
        y2 = int(y2 * scale_y) + CAM_Y1

        detected = True

        if matches[matchIndex] and faceDistance[matchIndex] < 0.55:

            person_id = str(studentIds[matchIndex]).strip()

            confidence = round((1 - faceDistance[matchIndex]) * 100, 2)

            attendance_result = markAttendance(person_id)

            if attendance_result == "ATTENDANCE MARKED":
                status_message = "ATTENDANCE MARKED"
                status_color = GREEN

            cv2.rectangle(ui, (x1, y1), (x2, y2), GREEN, 3)

            cv2.rectangle(ui, (x1, y2 - 38), (x2, y2), GREEN, -1)

            cv2.putText(ui, person_id,
                        (x1 + 10, y2 - 10),
                        cv2.FONT_HERSHEY_DUPLEX, 0.75, DARK, 2)

            cv2.putText(ui, "NAME", (930, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)

            cv2.putText(ui, person_id, (930, 250),
                        cv2.FONT_HERSHEY_DUPLEX, 1, WHITE, 2)

            cv2.putText(ui, "MACTCHED FACE", (930, 330),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)

            cv2.putText(ui, f"{confidence}%", (930, 380),
                        cv2.FONT_HERSHEY_DUPLEX, 1, CYAN, 2)

        else:

            status_message = "FACE NOT REGISTERED"
            status_color = RED

            cv2.rectangle(ui, (x1, y1), (x2, y2), RED, 3)

            cv2.rectangle(ui, (x1, y2 - 38), (x2, y2), RED, -1)

            cv2.putText(ui, "UNKNOWN",
                        (x1 + 10, y2 - 10),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, WHITE, 2)

    if not detected:

        pulse = int(abs(math.sin(frame_counter * 0.08)) * 10)

        cv2.circle(ui, (1070, 250), 50 + pulse, CYAN, 2)

        cv2.putText(ui, "SCAN", (1025, 260),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, CYAN, 2)

        status_message = "WAITING FOR FACE"
        status_color = CYAN

    cv2.rectangle(ui, (910, 450), (1230, 540), CARD, -1)

    cv2.putText(ui, "CURRENT STATUS", (940, 485),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1)

    cv2.putText(ui, status_message, (940, 525),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, status_color, 2)

    cv2.putText(ui, "RECENT ATTENDANCE", (930, 610),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 1)

    yPos = 650

    for person in reversed(recentAttendance):

        cv2.circle(ui, (940, yPos - 5), 5, GREEN, -1)

        cv2.putText(ui, str(person), (960, yPos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)

        yPos += 30

    cv2.putText(ui, "Press Q to Exit",
                (30, 715),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GRAY, 1)

    cv2.imshow("Face Attendance System", ui)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()