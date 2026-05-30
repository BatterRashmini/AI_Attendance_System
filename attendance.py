import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime

path = 'students'
images = []
classNames = []

# Load student images
myList = os.listdir(path)

for cl in myList:
    curImg = cv2.imread(os.path.join(path, cl))

    if curImg is not None:
        images.append(curImg)
        # Example: Rashmini_1.jpg -> RASHMINI
        classNames.append(
            os.path.splitext(cl)[0].split('_')[0].upper()
        )

# Encode faces safely
def findEncodings(images):
    encodeList = []

    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(img)

        if len(encodings) > 0:
            encodeList.append(encodings[0])
        else:
            print("Face not detected in one image, skipped")

    return encodeList

# Save attendance
def markAttendance(name):
    with open('attendance.csv', 'a+') as f:
        f.seek(0)
        myDataList = f.readlines()
        nameList = []

        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])

        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')

print("Encoding faces...")
encodeListKnown = findEncodings(images)
print("Encoding Complete")

# Open camera
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    if not success:
        print("Camera not working")
        break

    # Resize for faster detection
    imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgSmall)
    encodesCurFrame = face_recognition.face_encodings(
        imgSmall, facesCurFrame
    )

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        # Compare face
        faceDis = face_recognition.face_distance(
            encodeListKnown, encodeFace
        )

        matchIndex = np.argmin(faceDis)

        # Face box position
        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4

        # Default = UNKNOWN
        name = "UNKNOWN"
        boxColor = (0, 0, 255)  # Red

        # Strict matching
        if faceDis[matchIndex] < 0.40:
            name = classNames[matchIndex]
            boxColor = (0, 255, 0)  # Green
            markAttendance(name)

        # Draw box
        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            boxColor,
            2
        )

        # Draw label box
        cv2.rectangle(
            img,
            (x1, y2 - 35),
            (x2, y2),
            boxColor,
            cv2.FILLED
        )

        # Show name
        cv2.putText(
            img,
            name,
            (x1 + 6, y2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

    cv2.imshow("Attendance System", img)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()