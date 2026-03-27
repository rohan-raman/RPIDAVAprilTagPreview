from picamera2 import Picamera2
import cv2
from dt_apriltags import Detector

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

# Initialize AprilTag detector with dt-apriltags
print("Starting detector...")
detector = Detector(
    families="tag36h11",
    nthreads=1,
    quad_decimate=1.0,
    quad_sigma=0.0,
    refine_edges=1,
    decode_sharpening=0.25,
    debug=0
)

# Constants
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_CENTER_X = FRAME_WIDTH // 2  # 320
FRAME_CENTER_Y = FRAME_HEIGHT // 2  # 240
DEAD_ZONE = 50  # Pixels from center to count as "centered"

# Camera parameters (optional - for pose estimation)
# If you know your camera's intrinsic parameters, you can add them here
# fx, fy = focal length in pixels
# cx, cy = principal point (usually image center)
CAMERA_PARAMS = None  # Set to [fx, fy, cx, cy] if known
TAG_SIZE = 0.05  # Tag size in meters (if using pose estimation)

print("\n" + "=" * 50)
print("AprilTag Detector Ready (dt-apriltags)")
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

try:
    while True:
        # --- Capture Frame ---
        frame = picam2.capture_array()

        # --- Convert to Grayscale ---
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # --- Detect AprilTags ---
        # If you have camera parameters, you can get pose estimation:
        # tags = detector.detect(gray, estimate_tag_pose=True,
        #                        camera_params=CAMERA_PARAMS, tag_size=TAG_SIZE)
        tags = detector.detect(gray)

        # --- Draw Center Line (for reference) ---
        cv2.line(frame,
                 (FRAME_CENTER_X, 0),
                 (FRAME_CENTER_X, FRAME_HEIGHT),
                 (100, 100, 100), 1)

        # --- Draw Dead Zone ---
        overlay = frame.copy()
        cv2.rectangle(overlay,
                      (FRAME_CENTER_X - DEAD_ZONE, 0),
                      (FRAME_CENTER_X + DEAD_ZONE, FRAME_HEIGHT),
                      (50, 50, 50), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # --- Process Each Tag ---
        for tag in tags:
            # Get tag properties from dt-apriltags Detection object
            tag_id = tag.tag_id
            tag_family = tag.tag_family.decode('utf-8') if isinstance(tag.tag_family, bytes) else tag.tag_family
            center = tag.center
            corners = tag.corners

            # Optional: Get decision margin (confidence)
            decision_margin = tag.decision_margin

            # Convert corners to integers for drawing
            corners_int = corners.astype(int)

            # Draw tag outline (green)
            for i in range(4):
                pt1 = tuple(corners_int[i])
                pt2 = tuple(corners_int[(i + 1) % 4])
                cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

            # Draw corner numbers (optional - helps understand orientation)
            for i, corner in enumerate(corners_int):
                cv2.putText(frame, str(i), tuple(corner),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

            # Get center coordinates
            center_x = int(center[0])
            center_y = int(center[1])

            # Draw center point (red)
            cv2.circle(frame, (center_x, center_y), 8, (0, 0, 255), -1)

            # Draw line from frame center to tag center (yellow)
            cv2.line(frame,
                     (FRAME_CENTER_X, FRAME_CENTER_Y),
                     (center_x, center_y),
                     (0, 255, 255), 2)

            # Show tag ID and confidence
            cv2.putText(frame, f"ID: {tag_id}",
                        (center_x - 30, center_y - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Conf: {decision_margin:.1f}",
                        (center_x - 30, center_y - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # --- Calculate Direction ---
            offset_x = center_x - FRAME_CENTER_X
            offset_y = center_y - FRAME_CENTER_Y

            if offset_x < -DEAD_ZONE:
                direction = "MOVE LEFT"
                arrow = "<<<"
                color = (0, 165, 255)  # Orange
            elif offset_x > DEAD_ZONE:
                direction = "MOVE RIGHT"
                arrow = ">>>"
                color = (0, 165, 255)  # Orange
            else:
                direction = "CENTERED"
                arrow = "OK!"
                color = (0, 255, 0)  # Green

            # Print to terminal
            print(f"Tag {tag_id} | Center: ({center_x:3d}, {center_y:3d}) | "
                  f"Offset: {offset_x:+4d} | Conf: {decision_margin:.1f} | {direction}")

            # Show on screen
            cv2.putText(frame, f"{arrow} {direction}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Offset X: {offset_x:+d} px", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Offset Y: {offset_y:+d} px", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # --- No Tag Found ---
        if len(tags) == 0:
            cv2.putText(frame, "NO TAG FOUND", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, "Show AprilTag to camera", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        # --- Show Tag Count ---
        cv2.putText(frame, f"Tags: {len(tags)}", (FRAME_WIDTH - 100, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # --- Display Frame ---
        cv2.imshow("AprilTag Detection (dt-apriltags)", frame)

        # --- Check for Quit ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nQuitting...")
            break

except KeyboardInterrupt:
    print("\nInterrupted by user...")

finally:
    # ============================================
    # CLEANUP
    # ============================================
    picam2.stop()
    cv2.destroyAllWindows()
    print("Done!")