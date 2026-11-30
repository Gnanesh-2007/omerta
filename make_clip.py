import cv2

SOURCE = r"C:\Users\maram\Downloads\AICity22_Track1_MTMC_Tracking\train\S01\c001\vdo.avi"
OUTPUT = "c001_demo.mp4"

cap = cv2.VideoCapture(SOURCE)

if not cap.isOpened():
    print("ERROR: Could not open video")
    print("Path:", SOURCE)
    raise SystemExit(1)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Video opened successfully!")
print("FPS:", fps)
print("Resolution:", width, "x", height)

duration = 30
frames_to_copy = int(fps * duration)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    OUTPUT,
    fourcc,
    fps,
    (width, height)
)

for i in range(frames_to_copy):
    ret, frame = cap.read()

    if not ret:
        print("Video ended at frame:", i)
        break

    out.write(frame)

cap.release()
out.release()

print("Created:", OUTPUT)