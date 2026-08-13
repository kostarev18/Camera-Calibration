import cv2
import numpy as np

PATTERN = (9, 6)      
SQUARE_MM = 28.0
CAMERA_INDEX = 1

# Known real-world locations of all board corners, in mm.
# Shape: (54, 3), where every Z value is 0 because the board is flat.
board_points = np.zeros((PATTERN[0] * PATTERN[1], 3), dtype=np.float64)
board_points[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
board_points *= SQUARE_MM

all_board_points = []
all_image_points = []

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read camera frame")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCorners(gray, PATTERN)
    view = frame.copy()

    if found:
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )

        cv2.drawChessboardCorners(view, PATTERN, corners, found)
        cv2.putText(view, "Board found: C = save this view",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    else:
        cv2.putText(view, "Board not found",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    cv2.putText(view, f"Views saved: {len(all_image_points)} | Q = finish",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

    cv2.imshow("Save chessboard correspondences", view)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("c") and found:
        all_board_points.append(board_points.copy())
        all_image_points.append(corners.reshape(-1, 2).astype(np.float64))
        print(f"Saved view {len(all_image_points)}")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

if len(all_image_points) < 3:
    raise RuntimeError("You need at least 3 views; capture 15–25 for a good result.")

world = np.stack(all_board_points)  # shape: (number_of_views, 54, 3)
pixels = np.stack(all_image_points) # shape: (number_of_views, 54, 2)

np.savez(
    "chessboard_correspondences.npz",
    world_points=world,
    image_points=pixels,
    pattern=np.array(PATTERN),
    square_size_mm=SQUARE_MM,
    image_size=np.array([640, 480])
)

print("\nSaved chessboard_correspondences.npz")
print("world_points shape:", world.shape)
print("image_points shape:", pixels.shape)