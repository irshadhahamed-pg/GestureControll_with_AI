import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import math


# --- Helper Functions ---
def is_hand_fist(lm):
    finger_tips = [lm[8], lm[12], lm[16], lm[20]]
    finger_pips = [lm[6], lm[10], lm[14], lm[18]]
    wrist = lm[0]
    return all(math.hypot(tip.x - wrist.x, tip.y - wrist.y) <
               math.hypot(pip.x - wrist.x, pip.y - wrist.y) for tip, pip in zip(finger_tips, finger_pips))


def get_smooth_curve(points, iterations=2):
    if len(points) < 3:
        return points
    for _ in range(iterations):
        smoothed = [points[0]]
        for i in range(len(points) - 1):
            p0 = points[i]
            p1 = points[i + 1]
            q = (int(0.75 * p0[0] + 0.25 * p1[0]), int(0.75 * p0[1] + 0.25 * p1[1]))
            r = (int(0.25 * p0[0] + 0.75 * p1[0]), int(0.25 * p0[1] + 0.75 * p1[1]))
            smoothed.extend([q, r])
        smoothed.append(points[-1])
        points = smoothed
    return points


# --- Initialization ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

WIDTH, HEIGHT = 1280, 720
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# Points storage: [blue, green, red, yellow]
all_pts = [[deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)]]
indexes = [0, 0, 0, 0]
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
colorIndex = 0

# State Variables
is_drawing_locked = False
pinch_ready = True
grab_locked = False
grabbed_stroke = None
grab_anchor = (0, 0)
active_tool = "DRAW"
prev_pointer = (0, 0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks and result.multi_handedness:
        drawing_hand = None
        color_hand = None

        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            if handedness.classification[0].label == "Right":
                drawing_hand = hand_landmarks
            else:
                color_hand = hand_landmarks

        # 1. CLEAR LOGIC (Dual Fist)
        if drawing_hand and color_hand:
            if is_hand_fist(drawing_hand.landmark) and is_hand_fist(color_hand.landmark):
                all_pts = [[deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)]]
                indexes = [0, 0, 0, 0]
                is_drawing_locked = False
                cv2.putText(frame, "CLEARED", (WIDTH // 2 - 100, HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255),
                            3)

        # 2. COLOR/TOOL HAND (Left Hand)
        if color_hand:
            lm = color_hand.landmark
            wrist = lm[0]
            thumb, pinky_tip = lm[4], lm[20]
            middle_mcp = lm[9]

            # Aspect-corrected distance scaling
            hand_size = math.hypot((middle_mcp.x - wrist.x) * WIDTH, (middle_mcp.y - wrist.y) * HEIGHT)

            # Distance logic for menus
            is_open_hand = all(math.hypot(lm[i].x - wrist.x, lm[i].y - wrist.y) >
                               math.hypot(lm[i - 2].x - wrist.x, lm[i - 2].y - wrist.y) for i in [8, 12, 16, 20])

            pinky_dist = math.hypot((pinky_tip.x - thumb.x) * WIDTH, (pinky_tip.y - thumb.y) * HEIGHT)
            is_tool_menu_active = (pinky_dist / hand_size < 0.35) if hand_size > 0 else False

            # Rotation Math
            palm_x, palm_y = int(middle_mcp.x * WIDTH), int(middle_mcp.y * HEIGHT)
            angle = (math.degrees(math.atan2(-(middle_mcp.y - wrist.y), middle_mcp.x - wrist.x)) + 360) % 360

            if is_tool_menu_active:
                tool_idx = min(int((angle % 90) / 30), 2)
                active_tool = ["DRAW", "GRAB", "ERASER"][tool_idx]

                # Draw Tool UI
                tool_colors = [(255, 0, 255), (0, 255, 255), (0, 0, 255)]
                for i, label in enumerate(["D", "G", "E"]):
                    ox, oy = int(70 * math.cos(math.radians(i * 40 + 30))), int(
                        70 * math.sin(math.radians(i * 40 + 30)))
                    cv2.circle(frame, (palm_x + ox, palm_y - oy), 25, tool_colors[i], -1)
                    cv2.putText(frame, label, (palm_x + ox - 8, palm_y - oy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 255), 2)
                    if i == tool_idx: cv2.circle(frame, (palm_x + ox, palm_y - oy), 32, (255, 255, 255), 3)

            elif is_open_hand:
                colorIndex = min(int((angle % 180) / 45), 3)
                for i, col in enumerate(colors):
                    ox, oy = int(70 * math.cos(math.radians(i * 90 + 45))), int(
                        70 * math.sin(math.radians(i * 90 + 45)))
                    cv2.circle(frame, (palm_x + ox, palm_y - oy), 25, col, -1)
                    if i == colorIndex: cv2.circle(frame, (palm_x + ox, palm_y - oy), 32, (255, 255, 255), 3)

        # 3. INTERACTION HAND (Right Hand)
        if drawing_hand:
            lm = drawing_hand.landmark
            wrist, middle_mcp = lm[0], lm[9]
            thumb, pointer_tip = lm[4], lm[8]
            cx, cy = int(pointer_tip.x * WIDTH), int(pointer_tip.y * HEIGHT)

            # Pointer Smoothing
            if prev_pointer != (0, 0):
                cx, cy = int(0.7 * cx + 0.3 * prev_pointer[0]), int(0.7 * cy + 0.3 * prev_pointer[1])
            prev_pointer = (cx, cy)

            # Depth and aspect-ratio invariant pinch distance
            hand_size = math.hypot((middle_mcp.x - wrist.x) * WIDTH, (middle_mcp.y - wrist.y) * HEIGHT)
            pinch_dist_px = math.hypot((pointer_tip.x - thumb.x) * WIDTH, (pointer_tip.y - thumb.y) * HEIGHT)
            pinch_ratio = pinch_dist_px / hand_size if hand_size > 0 else 1.0

            if active_tool == "DRAW":
                if pinch_ratio < 0.18:
                    if pinch_ready:
                        is_drawing_locked = not is_drawing_locked
                        pinch_ready = False
                        if not is_drawing_locked:  # Just finished a stroke
                            all_pts[colorIndex].append(deque(maxlen=1024))
                            indexes[colorIndex] += 1
                elif pinch_ratio > 0.28:
                    pinch_ready = True

                if is_drawing_locked:
                    cv2.circle(frame, (cx, cy), 15, (255, 0, 255), -1)
                    all_pts[colorIndex][indexes[colorIndex]].appendleft((cx, cy))
                else:
                    cv2.circle(frame, (cx, cy), 10, (255, 255, 255), 2)

            elif active_tool == "GRAB":
                if pinch_ratio < 0.25 or (grab_locked and pinch_ratio < 0.35):
                    if not grab_locked:
                        # Find closest stroke
                        best_stroke, min_d = None, 100
                        for color_list in all_pts:
                            for stroke in color_list:
                                for p in stroke:
                                    d = math.hypot(cx - p[0], cy - p[1])
                                    if d < min_d:
                                        min_d, best_stroke = d, stroke
                        if best_stroke:
                            grab_locked, grabbed_stroke, grab_anchor = True, best_stroke, (cx, cy)
                    else:
                        dx, dy = cx - grab_anchor[0], cy - grab_anchor[1]
                        for i in range(len(grabbed_stroke)):
                            p = grabbed_stroke[i]
                            grabbed_stroke[i] = (p[0] + dx, p[1] + dy)
                        grab_anchor = (cx, cy)
                        cv2.circle(frame, (cx, cy), 15, (0, 255, 255), -1)
                else:
                    grab_locked = False
                    cv2.circle(frame, (cx, cy), 10, (0, 255, 255), 2)

            elif active_tool == "ERASER":
                if pinch_ratio < 0.25:
                    for color_list in all_pts:
                        for stroke in color_list[:]:
                            if any(math.hypot(cx - p[0], cy - p[1]) < 40 for p in stroke):
                                color_list.remove(stroke)
                                # Reset index to avoid out of bounds
                                color_idx_pos = all_pts.index(color_list)
                                if not color_list: color_list.append(deque(maxlen=1024))
                                indexes[color_idx_pos] = len(color_list) - 1
                    cv2.circle(frame, (cx, cy), 20, (0, 0, 255), -1)
                else:
                    cv2.circle(frame, (cx, cy), 15, (0, 0, 255), 2)
        else:
            prev_pointer = (0, 0)

    # 4. RENDER
    for i, color_list in enumerate(all_pts):
        for stroke in color_list:
            pts = list(stroke)
            if len(pts) > 2:
                smooth_pts = get_smooth_curve(pts, iterations=2)
                cv2.polylines(frame, [np.array(smooth_pts, np.int32)], False, colors[i], 4, cv2.LINE_AA)
            elif len(pts) == 2:
                cv2.line(frame, pts[0], pts[1], colors[i], 4, cv2.LINE_AA)

    cv2.imshow("AR Canvas", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()