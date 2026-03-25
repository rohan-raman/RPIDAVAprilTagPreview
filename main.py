from picamera2 import Picamera2
import cv2
from pupil_apriltags import Detector

# ============================================
# SETUP
# ============================================

# Initialize camera
print("Starting camera...")
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()

# Initialize AprilTag detector
print("Starting detector...")
detector = Detector(families="tag36h11")

# Constants
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_CENTER_X = FRAME_WIDTH // 2  # 320
DEAD_ZONE = 50  # Pixels from center to count as "centered"

print("\n" + "=" * 50)
print("AprilTag Detector Ready!")
print("=" * 50)
print(f"Frame size: {FRAME_WIDTH}x{FRAME_HEIGHT}")
print(f"Center X: {FRAME_CENTER_X}")
print(f"Dead zone: ±{DEAD_ZONE} pixels")
print("\nHold an AprilTag (tag36h11 family) in front of camera")
print("Press 'q' to quit")
print("=" * 50 + "\n")

# ============================================
# MAIN LOOP
# ============================================

while True:
    # --- Capture Frame ---
    frame = picam2.capture_array()

    # --- Convert to Grayscale ---
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    # --- Detect AprilTags ---
    tags = detector.detect(gray)

    # --- Draw Center Line (for reference) ---
    cv2.line(frame,
             (FRAME_CENTER_X, 0),
             (FRAME_CENTER_X, FRAME_HEIGHT),
             (100, 100, 100), 1)

    # --- Draw Dead Zone ---
    cv2.rectangle(frame,
                  (FRAME_CENTER_X - DEAD_ZONE, 0),
                  (FRAME_CENTER_X + DEAD_ZONE, FRAME_HEIGHT),
                  (50, 50, 50), -1)  # Filled gray rectangle

    # --- Process Each Tag ---
    for tag in tags:
        # Get corners and convert to integers
        corners = tag.corners.astype(int)

        # Draw tag outline (green)
        for i in range(4):
            cv2.line(frame,
                     tuple(corners[i]),
                     tuple(corners[(i + 1) % 4]),
                     (0, 255, 0), 2)

        # Get center
        center_x = int(tag.center[0])
        center_y = int(tag.center[1])

        # Draw center point (red)
        cv2.circle(frame, (center_x, center_y), 8, (0, 0, 255), -1)

        # Draw line from frame center to tag center (yellow)
        cv2.line(frame,
                 (FRAME_CENTER_X, FRAME_HEIGHT // 2),
                 (center_x, center_y),
                 (0, 255, 255), 2)

        # Show tag ID
        cv2.putText(frame, f"ID: {tag.tag_id}",
                    (center_x - 30, center_y - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # --- Calculate Direction ---
        offset = center_x - FRAME_CENTER_X

        if offset < -DEAD_ZONE:
            direction = "MOVE LEFT"
            arrow = "<<<"
            color = (0, 165, 255)  # Orange
        elif offset > DEAD_ZONE:
            direction = "MOVE RIGHT"
            arrow = ">>>"
            color = (0, 165, 255)  # Orange
        else:
            direction = "CENTERED"
            arrow = "OK!"
            color = (0, 255, 0)  # Green

        # Print to terminal
        print(f"Tag {tag.tag_id} | X: {center_x:3d} | Offset: {offset:+4d} | {direction}")

        # Show on screen
        cv2.putText(frame, f"{arrow} {direction}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Offset: {offset:+d} px", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # --- No Tag Found ---
    if len(tags) == 0:
        cv2.putText(frame, "NO TAG FOUND", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, "Show AprilTag to camera", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

    # --- Display Frame ---
    cv2.imshow("AprilTag Detection", frame)

    # --- Check for Quit ---
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\nQuitting...")
        break

# ============================================
# CLEANUP
# ============================================
picam2.stop()
cv2.destroyAllWindows()
print("Done!")