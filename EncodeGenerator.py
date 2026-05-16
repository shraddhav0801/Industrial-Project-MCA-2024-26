import cv2
import face_recognition
import pickle
import os

folderPath = 'Images'
pathList = os.listdir(folderPath)
pathList = [p for p in pathList if not p.startswith('.')]

imgList = []
studentIds = []

for path in pathList:
    imgList.append(cv2.imread(os.path.join(folderPath, path)))
    studentIds.append(os.path.splitext(path)[0])

print(f"Students Found: {len(studentIds)}")
print(f"IDs: {studentIds}")

def findEncodings(imagesList):
    encodeList = []                          # ← fixed indent
    for idx, img in enumerate(imagesList):   # ← fixed indent
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
        print(f"  [{idx + 1}/{len(imagesList)}] Encoded: {studentIds[idx]}")
    return encodeList                        # ← fixed indent

encodeListKnown = findEncodings(imgList)

with open("EncodeFile.p", 'wb') as f:
    pickle.dump([encodeListKnown, studentIds], f)

print("Done! EncodeFile.p saved.")