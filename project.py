import cv2
import mediapipe as mp
import numpy as np
import math
import time

# One-hand air drawing. Hover over on-screen controls; pinch to draw.
# Make a fist to zoom in and open the whole hand to zoom out.

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open the camera. Check camera permission or try camera index 1.")

hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

colors = [
    (0, 0, 255),      # red
    (0, 165, 255),    # orange
    (0, 255, 255),    # yellow
    (0, 255, 0),      # green
    (255, 0, 0),      # blue
]
color_names = ["RED", "ORANGE", "YELLOW", "GREEN", "BLUE"]
color_index = 0
mode = "PEN"
zoom = 1.0
target_zoom = 1.0
min_zoom, max_zoom = 1.0, 3.0
zoom_smoothing = 0.16

canvas = None
ink_mask = None
last_point = None
shape_start = None
shape_end = None
was_pinching = False
pinch_threshold = 42
smoothed_cursor = None
smoothed_finger = None
hover_target = None
hover_started = 0.0
hover_fired = False
HOVER_SECONDS = 2.0
zoom_pose_candidate = "NEUTRAL"
zoom_pose_frames = 0
exit_app = False


def inside(point, rect):
    x, y = point
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def joint_angle(mcp, pip, tip, width, height):
    """Return the bend angle at a finger's middle joint in degrees."""
    ax, ay = (mcp.x - pip.x) * width, (mcp.y - pip.y) * height
    bx, by = (tip.x - pip.x) * width, (tip.y - pip.y) * height
    lengths = math.hypot(ax, ay) * math.hypot(bx, by)
    if lengths == 0:
        return 0.0
    cosine = max(-1.0, min(1.0, (ax * bx + ay * by) / lengths))
    return math.degrees(math.acos(cosine))


def draw_shape(image, start, end, color, thickness, selected_mode):
    if selected_mode == "LINE":
        cv2.line(image, start, end, color, thickness)
    elif selected_mode == "BOX":
        cv2.rectangle(image, start, end, color, thickness)
    elif selected_mode == "CIRCLE":
        radius = max(1, int(math.hypot(end[0] - start[0], end[1] - start[1])))
        cv2.circle(image, start, radius, color, thickness)


def make_button(frame, label, rect, active=False, hovered=False, color=None):
    x1, y1, x2, y2 = rect
    fill = color if color is not None else ((70, 125, 75) if active else (48, 52, 60))
    if hovered:
        fill = tuple(min(255, int(c * 1.45)) for c in fill)
    cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 220, 220), 1)
    cv2.putText(frame, label, (x1 + 8, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.47, (255, 255, 255), 1, cv2.LINE_AA)


try:
    while not exit_app:
        ok, raw_frame = camera.read()
        if not ok:
            break
        raw_frame = cv2.flip(raw_frame, 1)
        raw_h, raw_w = raw_frame.shape[:2]

        # Ease toward the requested zoom so the camera view changes smoothly.
        zoom += (target_zoom - zoom) * zoom_smoothing
        if abs(target_zoom - zoom) < 0.008:
            zoom = target_zoom

        # Digital zoom responds to a closed fist or fully open hand.
        if zoom > 1.001:
            crop_w = max(1, int(raw_w / zoom))
            crop_h = max(1, int(raw_h / zoom))
            left = (raw_w - crop_w) // 2
            top = (raw_h - crop_h) // 2
            frame = cv2.resize(raw_frame[top:top + crop_h, left:left + crop_w], (raw_w, raw_h))
        else:
            frame = raw_frame

        height, width = frame.shape[:2]
        if canvas is None:
            canvas = np.zeros_like(frame)
            ink_mask = np.zeros((height, width), dtype=np.uint8)

        # Two-row toolbar at the bottom of the camera window.
        margin = 10
        gap = 7
        toolbar_h = 122
        toolbar_top = height - toolbar_h
        row1_y1, row1_y2 = toolbar_top + 8, toolbar_top + 52
        row2_y1, row2_y2 = toolbar_top + 62, toolbar_top + 106
        btn_w = max(62, min(91, (width - 2 * margin - 7 * gap) // 8))
        labels = ["PEN", "ERASE", "LINE", "BOX", "CIRCLE"]
        buttons = {}
        x = margin
        for label in labels:
            buttons[label] = (x, row1_y1, x + btn_w, row1_y2)
            x += btn_w + gap

        # Five color swatches.
        swatch_w = max(36, min(75, (int(width * 0.40) - 4 * gap) // 5))
        x = margin
        for i, name in enumerate(color_names):
            buttons[f"COLOR{i}"] = (x, row2_y1, x + swatch_w, row2_y2)
            x += swatch_w + gap

        # Clear and exit stay on screen; zoom uses hand poses instead of buttons.
        buttons["CLEAR"] = (int(width * 0.78), row2_y1, int(width * 0.88), row2_y2)
        buttons["EXIT"] = (int(width * 0.90), row2_y1, width - margin, row2_y2)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        point = None                 # index fingertip; used to hover over controls
        finger_point = None          # index fingertip; used for drawing
        pinching = False
        pinch_started = False
        pinch_ended = False
        zoom_pose = "NEUTRAL"
        raw_zoom_pose = "NEUTRAL"

        if result.multi_hand_landmarks:
            landmarks = result.multi_hand_landmarks[0].landmark
            index_tip = (int(landmarks[8].x * width), int(landmarks[8].y * height))
            thumb = (int(landmarks[4].x * width), int(landmarks[4].y * height))
            finger_point = index_tip
            pinch_distance = math.hypot(index_tip[0] - thumb[0], index_tip[1] - thumb[1])

            # Require clear finger poses. A casual curl or pen pinch is neutral;
            # a fist needs all four fingers strongly folded, while an open hand
            # needs all four fingers nearly straight.
            finger_angles = [
                joint_angle(landmarks[mcp], landmarks[pip], landmarks[tip], width, height)
                for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
            ]
            if all(angle < 112 for angle in finger_angles):
                raw_zoom_pose = "FIST"
            elif all(angle > 158 for angle in finger_angles):
                raw_zoom_pose = "OPEN"

            # Scale pinch sensitivity with the detected palm so it works at
            # different camera distances. Separate close/open thresholds avoid flicker.
            palm_dx = (landmarks[5].x - landmarks[17].x) * width
            palm_dy = (landmarks[5].y - landmarks[17].y) * height
            palm_width = math.hypot(palm_dx, palm_dy)
            pinch_threshold = max(30, min(65, palm_width * 0.65))
            release_threshold = pinch_threshold * 1.45
            pinching = pinch_distance < (release_threshold if was_pinching else pinch_threshold)

            # Ignore brief misclassifications, and let a confirmed full fist
            # take priority over the drawing pinch.
            if raw_zoom_pose == zoom_pose_candidate:
                zoom_pose_frames += 1
            else:
                zoom_pose_candidate = raw_zoom_pose
                zoom_pose_frames = 1
            if zoom_pose_frames >= 6:
                zoom_pose = zoom_pose_candidate
            # Suppress drawing as soon as a full-fist pose appears, even while
            # the short confirmation window is still running.
            if raw_zoom_pose == "FIST" or zoom_pose == "FIST":
                pinching = False
            if zoom_pose == "FIST":
                target_zoom = min(max_zoom, target_zoom + 0.012)
            elif zoom_pose == "OPEN":
                target_zoom = max(min_zoom, target_zoom - 0.012)

            target = index_tip
            if smoothed_cursor is None:
                smoothed_cursor = target
                smoothed_finger = index_tip
            else:
                smoothed_cursor = (int(smoothed_cursor[0] * 0.55 + target[0] * 0.45),
                                   int(smoothed_cursor[1] * 0.55 + target[1] * 0.45))
                smoothed_finger = (int(smoothed_finger[0] * 0.55 + index_tip[0] * 0.45),
                                   int(smoothed_finger[1] * 0.55 + index_tip[1] * 0.45))
            point = smoothed_cursor
            finger_point = smoothed_finger
            pinch_started = pinching and not was_pinching
            pinch_ended = was_pinching and not pinching
        else:
            zoom_pose_candidate = "NEUTRAL"
            zoom_pose_frames = 0
            smoothed_cursor = None
            smoothed_finger = None
            last_point = None
            shape_start = None
            shape_end = None

        # Draw the tracked hand joints and bones as an x-ray style overlay.
        if result.multi_hand_landmarks:
            hand_style = mp.solutions.drawing_utils.DrawingSpec(
                color=(255, 220, 40), thickness=2, circle_radius=4
            )
            joint_style = mp.solutions.drawing_utils.DrawingSpec(
                color=(50, 255, 255), thickness=2, circle_radius=5
            )
            mp.solutions.drawing_utils.draw_landmarks(
                frame, result.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS,
                landmark_drawing_spec=joint_style,
                connection_drawing_spec=hand_style,
            )

        # Dwell over a button for two seconds to select it. The selection fires
        # once per hover; leave the button before choosing it again.
        current_hover = None
        if point is not None and not pinching and zoom_pose == "NEUTRAL":
            for label, rect in buttons.items():
                if inside(point, rect):
                    current_hover = label
                    break
        if current_hover != hover_target:
            hover_target = current_hover
            hover_started = time.monotonic()
            hover_fired = False
        hover_elapsed = time.monotonic() - hover_started if hover_target else 0.0
        if hover_target and not hover_fired and hover_elapsed >= HOVER_SECONDS:
            if hover_target in labels:
                mode = hover_target
                last_point = None
                shape_start = None
            elif hover_target.startswith("COLOR"):
                color_index = int(hover_target[-1])
            elif hover_target == "CLEAR":
                canvas[:] = 0
                ink_mask[:] = 0
                shape_start = None
            elif hover_target == "EXIT":
                exit_app = True
            hover_fired = True

        # Draw only above the bottom toolbar. Pinch and move to draw or erase.
        can_draw = finger_point is not None and finger_point[1] < toolbar_top
        if can_draw and pinching and mode in ("PEN", "ERASE"):
            if mode == "PEN":
                if last_point is None:
                    cv2.circle(canvas, finger_point, 4, colors[color_index], -1)
                    cv2.circle(ink_mask, finger_point, 4, 255, -1)
                else:
                    cv2.line(canvas, last_point, finger_point, colors[color_index], 8, cv2.LINE_AA)
                    cv2.line(ink_mask, last_point, finger_point, 255, 8, cv2.LINE_AA)
            else:
                cv2.circle(canvas, finger_point, 25, (0, 0, 0), -1)
                cv2.circle(ink_mask, finger_point, 25, 0, -1)
            last_point = finger_point
        elif mode in ("LINE", "BOX", "CIRCLE"):
            if finger_point is not None and pinch_started and finger_point[1] < toolbar_top:
                shape_start = finger_point
                shape_end = finger_point
            elif finger_point is not None and pinching and shape_start is not None:
                shape_end = finger_point
            elif pinch_ended and shape_start is not None and shape_end is not None:
                draw_shape(canvas, shape_start, shape_end, colors[color_index], 5, mode)
                draw_shape(ink_mask, shape_start, shape_end, 255, 5, mode)
                shape_start = None
                shape_end = None
                mode = "PEN"
            last_point = None
        else:
            last_point = None

        display = frame.copy()
        if np.any(ink_mask):
            display[ink_mask > 0] = canvas[ink_mask > 0]

        # Show shape preview while pinching.
        if shape_start is not None and shape_end is not None and mode in ("LINE", "BOX", "CIRCLE"):
            preview = display.copy()
            draw_shape(preview, shape_start, shape_end, colors[color_index], 5, mode)
            display = preview

        # Draw the toolbar over the bottom of the camera feed.
        cv2.rectangle(display, (0, toolbar_top), (width, height), (24, 27, 34), -1)
        for label in labels:
            rect = buttons[label]
            make_button(display, label, rect, active=(mode == label), hovered=(point is not None and inside(point, rect)))
        for i, name in enumerate(color_names):
            rect = buttons[f"COLOR{i}"]
            make_button(display, name, rect, active=(color_index == i),
                        hovered=(point is not None and inside(point, rect)), color=colors[i])
        make_button(display, "CLEAR", buttons["CLEAR"], hovered=(point is not None and inside(point, buttons["CLEAR"])))
        make_button(display, "EXIT", buttons["EXIT"], hovered=(point is not None and inside(point, buttons["EXIT"])))
        hint = f"Hover 2s to select | Pinch and move to draw | Zoom: {zoom:.1f}x | Fist = in, open hand = out"
        cv2.putText(display, hint, (12, max(24, toolbar_top - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        if zoom_pose != "NEUTRAL":
            gesture_text = "ZOOMING IN - FIST" if zoom_pose == "FIST" else "ZOOMING OUT - OPEN HAND"
            cv2.putText(display, gesture_text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if hover_target and not hover_fired:
            rect = buttons[hover_target]
            progress = min(1.0, hover_elapsed / HOVER_SECONDS)
            x1, y1, x2, y2 = rect
            cv2.rectangle(display, (x1, y2 - 4),
                          (x1 + int((x2 - x1) * progress), y2 - 1), (255, 255, 255), -1)

        # Draw the hand cursor on top of the UI so the user can aim at buttons.
        if point is not None:
            cursor_color = (0, 255, 255) if pinching else (255, 255, 255)
            cv2.circle(display, point, 13, cursor_color, 2)
            cv2.circle(display, point, 3, cursor_color, -1)

        cv2.imshow("One-Hand Air Draw", display)
        key = cv2.waitKey(1) & 0xFF
        # Q remains a backup exit key; normal use is the on-screen EXIT button.
        if key == ord("q"):
            break
        was_pinching = pinching
finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()
