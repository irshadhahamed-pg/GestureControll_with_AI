import cv2
import mediapipe as mp
import pyautogui
import math
import time
import sys
import os
import csv
import pickle
import numpy as np
import pandas as pd
from collections import deque
from sklearn.neighbors import KNeighborsClassifier
import tkinter as tk
from tkinter import ttk
from tkinter import filedialog

# ==========================================
# CONSTANTS & CONFIGURATION FILES
# ==========================================
DATA_FILE = "gestures.csv"  # Where your training data is saved.
MODEL_FILE = "brain.pkl"  # The saved AI model.
BOX_MARGIN = 150  # The margin for the "Active Area" tracking box.

# ==========================================
# PYAUTOGUI CONFIG
# ==========================================
pyautogui.FAILSAFE = False  # Disabled so you can easily touch screen corners
pyautogui.PAUSE = 0  # Remove annoying delay for instant movement

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def get_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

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


class Controller:
    # Cursor Smoothing Variables
    plocX, plocY = 0, 0
    clocX, clocY = 0, 0

    # State tracking
    left_clicked = False
    right_clicked = False

    # Joystick Scroll Variables
    scroll_anchor_x = None
    scroll_anchor_y = None

    @staticmethod
    def move_cursor(hand_landmarks, cam_w, cam_h, screen_w, screen_h, smoothing_val):
        # 1. Get raw index finger tip coordinates
        x_raw = hand_landmarks.landmark[8].x * cam_w
        y_raw = hand_landmarks.landmark[8].y * cam_h

        # 2. Map coordinates using the "Active Area" box
        x_mapped = np.interp(x_raw, [BOX_MARGIN, cam_w - BOX_MARGIN], [0, screen_w])
        y_mapped = np.interp(y_raw, [BOX_MARGIN, cam_h - BOX_MARGIN], [0, screen_h])

        # 3. Apply Dynamic Exponential Moving Average (EMA) Smoothing
        dx = x_mapped - Controller.plocX
        dy = y_mapped - Controller.plocY
        distance = math.hypot(dx, dy)
        
        # Dynamic smoothing scale relative to user interface configuration
        current_smoothing = smoothing_val
        if distance < 30: 
            current_smoothing = smoothing_val * 1.5  # Lock-in for precision clicking
        elif distance > 100:
            current_smoothing = smoothing_val * 0.4  # Free-flow for quick movement
            
        current_smoothing = max(1, current_smoothing)

        Controller.clocX = Controller.plocX + dx / current_smoothing
        Controller.clocY = Controller.plocY + dy / current_smoothing

        pyautogui.moveTo(Controller.clocX, Controller.clocY)
        Controller.plocX, Controller.plocY = Controller.clocX, Controller.clocY

    @staticmethod
    def handle_scroll(hand_landmarks, cam_w, cam_h):
        # Use thumb or index tip as the stable anchor coordinate for relative scrolling
        x_raw = hand_landmarks.landmark[8].x * cam_w
        y_raw = hand_landmarks.landmark[8].y * cam_h

        # Set the anchor when the gesture first starts
        if Controller.scroll_anchor_x is None or Controller.scroll_anchor_y is None:
            Controller.scroll_anchor_x = x_raw
            Controller.scroll_anchor_y = y_raw
            return

        # Calculate distance from the anchor
        dx = x_raw - Controller.scroll_anchor_x
        dy = y_raw - Controller.scroll_anchor_y

        deadzone = 20  # Delay before scroll begins relative to the anchor point
        scroll_speed = 30  # Base scrolling speed per tick

        # Vertical Scrolling
        if dy < -deadzone:
            pyautogui.scroll(scroll_speed) 
            Controller.scroll_anchor_y = y_raw # Reset anchor so it continuously scrolls upwards while pulling
        elif dy > deadzone:
            pyautogui.scroll(-scroll_speed) 
            Controller.scroll_anchor_y = y_raw

        # Horizontal Scrolling
        if dx < -deadzone:
            pyautogui.keyDown('shift')
            pyautogui.scroll(scroll_speed)  
            pyautogui.keyUp('shift')
            Controller.scroll_anchor_x = x_raw
        elif dx > deadzone:
            pyautogui.keyDown('shift')
            pyautogui.scroll(-scroll_speed)  
            pyautogui.keyUp('shift')
            Controller.scroll_anchor_x = x_raw


class GestureController:
    def __init__(self, test_mode, training_mode, ai_mode, ai_test_mode, smoothing, resolution, app_mode, model_file="brain.pkl", data_file="gestures.csv"):
        self.test_mode = test_mode
        self.training_mode = training_mode
        self.ai_mode = ai_mode
        self.ai_test_mode = ai_test_mode
        self.smoothing_val = smoothing
        self.app_mode = app_mode # Starts with GUI requested scope ("CONTROL" or "CANVAS")
        self.model_file = model_file
        self.data_file = data_file

        # Load AI Model if AI Mode is Enabled inside the UI
        self.ai_model = None
        if self.ai_mode:
            if os.path.exists(self.model_file):
                with open(self.model_file, "rb") as f:
                    self.ai_model = pickle.load(f)
                print("AI Brain Loaded Successfully!")
            else:
                print("WARNING: AI_MODE is True, but no brain.pkl found. Falling back to Math Mode.")
                self.ai_mode = False

        self.gc_mode = 1
        self.cap = cv2.VideoCapture(0)

        # Parse res string like 1280x720
        res_split = resolution.split('x')
        self.cam_w = int(res_split[0])
        self.cam_h = int(res_split[1])
        
        self.cap.set(3, self.cam_w)
        self.cap.set(4, self.cam_h)

        self.screen_w, self.screen_h = pyautogui.size()

        # --- PC CONTROL (GestuDrive) VARIABLES ---
        self.fist_count = 0
        self.is_fist_currently = False
        self.last_fist_time = 0

        self.notification_time = 0
        self.notification_text = ""

        # AI labels
        self.ai_labels = ["Idle", "Pointer", "Left_Click", "Right_Click", "Scroll", "Fist"]
        self.current_label_idx = 0
        self.sample_counts = {label: 0 for label in self.ai_labels}
        self.load_sample_counts()
        
        # --- AR CANVAS VARIABLES ---
        # Points storage: [blue, green, red, yellow]
        self.all_pts = [[deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)]]
        self.indexes = [0, 0, 0, 0]
        self.colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
        self.colorIndex = 0

        # AR State Variables
        self.is_drawing_locked = False
        self.pinch_ready = True
        self.grab_locked = False
        self.grabbed_stroke = None
        self.grab_anchor = (0, 0)
        self.active_tool = "DRAW"
        self.prev_pointer = (0, 0)

    # --- AI LEARNING HELPER FUNCTIONS ---
    def load_sample_counts(self):
        if os.path.exists(self.data_file):
            try:
                df = pd.read_csv(self.data_file, header=None)
                if not df.empty:
                    counts = df.iloc[:, -1].value_counts().to_dict()
                    for label, count in counts.items():
                        if label in self.sample_counts:
                            self.sample_counts[label] = count
            except Exception as e:
                print(f"Notice: Could not load previous sample counts ({e}). Starting from 0.")

    def save_data(self, landmarks, label):
        flat = []
        for lm in landmarks:
            flat.extend([lm.x, lm.y, lm.z])
        flat.append(label)
        with open(self.data_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(flat)

        self.sample_counts[label] += 1
        self.notification_text = f"Saved: {label}"
        self.notification_time = time.time()

    def train_ai(self):
        if not os.path.exists(self.data_file):
            print("No data collected yet!")
            return

        print("Training AI Brain...")
        try:
            df = pd.read_csv(self.data_file, header=None)
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            knn = KNeighborsClassifier(n_neighbors=3)
            knn.fit(X, y)
            with open(self.model_file, "wb") as f:
                pickle.dump(knn, f)

            self.notification_text = "AI TRAINED SUCCESSFULLY!"
            self.notification_time = time.time()
            print("Model Saved!")
        except Exception as e:
            print(f"Training Failed: {e}")
            self.notification_text = "TRAINING FAILED!"
            self.notification_time = time.time()

    def start(self):
        print(f"TEST_MODE: {'ON' if self.test_mode else 'OFF'} | TRAINING_MODE: {'ON' if self.training_mode else 'OFF'} | AI_MODE: {'ON' if self.ai_mode else 'OFF'}")

        # Increased to 2 hands due to AR Canvas requirements
        with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.8, min_tracking_confidence=0.8) as hands:
            while self.cap.isOpened() and self.gc_mode:
                success, frame = self.cap.read()
                if not success: continue

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False
                results = hands.process(rgb_frame)

                # ===============================================
                # KEYBINDINGS
                # ===============================================
                key = cv2.waitKey(5) & 0xFF
                if key == 13 or key == 27:  # Enter or ESC
                    break
                if key == ord('e'):
                    print("Shutting down...")
                    break
                if key == 9:  # TAB KEY
                    self.app_mode = "CANVAS" if self.app_mode == "CONTROL" else "CONTROL"
                    print(f"Switched app mode to {self.app_mode}")
                    
                # ===============================================
                # MODE 1: PC CONTROL ROUTING
                # ===============================================
                if self.app_mode == "CONTROL":
                    
                    if self.test_mode:
                        # Draw inner bounding box
                        cv2.rectangle(frame, (BOX_MARGIN, BOX_MARGIN), (self.cam_w - BOX_MARGIN, self.cam_h - BOX_MARGIN), (255, 0, 255), 2)
                        # Draw visual overlay
                        cv2.putText(frame, "CONTROL MODE [Hit TAB to swap to Canvas]", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                    detected_gesture = "Idle"
                    
                    if results.multi_hand_landmarks:
                        # Grab primary right hand if available, otherwise just use the first detected hand
                        hand_landmarks = None
                        for h_lm, h_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                            if h_handedness.classification[0].label == "Right":
                                hand_landmarks = h_lm
                                break
                                
                        if not hand_landmarks:
                            hand_landmarks = results.multi_hand_landmarks[0]
                            
                        lm = hand_landmarks.landmark

                        if self.test_mode:
                            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                        # --- 1. DETERMINE GESTURE ---
                        pinch_dist = get_distance(lm[4], lm[8])
                        
                        # Absolute Overwrite: If thumb and index are squeezed together, ALWAYS assume scroll
                        if pinch_dist < 0.05:
                            detected_gesture = "Scroll"
                            
                        # If AI model is engaged and we are not forcing scroll
                        elif self.ai_mode and self.ai_model is not None:
                            flat_landmarks = []
                            for point in lm:
                                flat_landmarks.extend([point.x, point.y, point.z])
                            try:
                                detected_gesture = self.ai_model.predict([flat_landmarks])[0]
                            except:
                                detected_gesture = "Idle"
                                
                        # Otherwise fall back to Math / Geometry inference
                        else:
                            fingers = []
                            fingers.append(get_distance(lm[4], lm[17]) > get_distance(lm[3], lm[17]))
                            for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
                                fingers.append(lm[tip].y < lm[pip].y)

                            if fingers == [False, False, False, False, False]:
                                detected_gesture = "Fist"
                            elif fingers == [False, True, False, False, False]:
                                detected_gesture = "Pointer"
                            elif fingers == [False, True, True, False, False]:
                                if get_distance(lm[8], lm[12]) < 0.05:
                                    detected_gesture = "Left_Click"
                                else:
                                    detected_gesture = "Right_Click"
                            else:
                                detected_gesture = "Idle"

                        # --- 2. EXECUTE ACTIONS ---
                        if not self.training_mode and not self.ai_test_mode:
                            # Triple Fist Exit Logic
                            if self.fist_count > 0 and (time.time() - self.last_fist_time) > 2.5:
                                self.fist_count = 0

                            if detected_gesture == "Fist":
                                if not self.is_fist_currently:
                                    self.fist_count += 1
                                    self.last_fist_time = time.time()
                                    self.is_fist_currently = True
                                    if self.fist_count >= 3:
                                        sys.exit(0)
                            else:
                                self.is_fist_currently = False

                            # Scroll Logic Execute
                            if detected_gesture == "Scroll":
                                Controller.handle_scroll(hand_landmarks, self.cam_w, self.cam_h)
                            else:
                                Controller.scroll_anchor_x = None
                                Controller.scroll_anchor_y = None

                            # Cursor & Click Execute
                            if detected_gesture in ["Pointer", "Left_Click", "Right_Click"]:
                                Controller.move_cursor(hand_landmarks, self.cam_w, self.cam_h, self.screen_w, self.screen_h, self.smoothing_val)

                            if detected_gesture == "Pointer":
                                Controller.left_clicked = False
                                Controller.right_clicked = False
                            elif detected_gesture == "Left_Click":
                                if not Controller.left_clicked:
                                    pyautogui.click()
                                    Controller.left_clicked = True
                            elif detected_gesture == "Right_Click":
                                if not Controller.right_clicked:
                                    pyautogui.click(button='right')
                                    Controller.right_clicked = True

                    # UI overlays
                    if self.test_mode:
                        cv2.putText(frame, f"State: {detected_gesture}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                        if self.ai_test_mode:
                            cv2.putText(frame, "AI TEST MODE ON: ACTIONS DISABLED", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                        if not self.training_mode and not self.ai_test_mode and self.fist_count > 0:
                            cv2.putText(frame, f"EXIT WARNING: {self.fist_count}/3 Fists", (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                        if time.time() - self.notification_time < 1.5:
                            cv2.putText(frame, self.notification_text, (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)
                            
                        if self.training_mode:
                            if key == ord('l'):
                                self.current_label_idx = (self.current_label_idx + 1) % len(self.ai_labels)
                            elif key == ord('c') and results.multi_hand_landmarks:
                                active_label = self.ai_labels[self.current_label_idx]
                                self.save_data(results.multi_hand_landmarks[0].landmark, active_label)
                            elif key == ord('t'):
                                self.train_ai()

                            cv2.putText(frame, "--- AI DATA COLLECTION ---", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            y_offset = 180
                            for i, label in enumerate(self.ai_labels):
                                prefix = ">> " if i == self.current_label_idx else "   "
                                color = (0, 255, 0) if i == self.current_label_idx else (255, 255, 255)
                                count = self.sample_counts[label]
                                cv2.putText(frame, f"{prefix}{label}: {count} samples", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                y_offset += 25
                            cv2.putText(frame, "[L] Cycle | [C] Capture | [T] Train | [E] Exit", (10, y_offset + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                
                # ===============================================
                # MODE 2: AR CANVAS ROUTING
                # ===============================================
                elif self.app_mode == "CANVAS":
                    if self.test_mode:
                        cv2.putText(frame, "CANVAS MODE [Hit TAB to swap to PC Control]", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 255), 2)

                    WIDTH, HEIGHT = self.cam_w, self.cam_h
                    if results.multi_hand_landmarks and results.multi_handedness:
                        drawing_hand = None
                        color_hand = None

                        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                            if handedness.classification[0].label == "Right":
                                drawing_hand = hand_landmarks
                            else:
                                color_hand = hand_landmarks

                        # 1. CLEAR LOGIC (Dual Fist)
                        if drawing_hand and color_hand:
                            if is_hand_fist(drawing_hand.landmark) and is_hand_fist(color_hand.landmark):
                                self.all_pts = [[deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)], [deque(maxlen=1024)]]
                                self.indexes = [0, 0, 0, 0]
                                self.is_drawing_locked = False
                                cv2.putText(frame, "CLEARED", (WIDTH // 2 - 100, HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

                        # 2. COLOR/TOOL HAND (Left Hand)
                        if color_hand:
                            lm = color_hand.landmark
                            wrist = lm[0]
                            thumb, pinky_tip = lm[4], lm[20]
                            middle_mcp = lm[9]

                            hand_size = math.hypot((middle_mcp.x - wrist.x) * WIDTH, (middle_mcp.y - wrist.y) * HEIGHT)

                            is_open_hand = all(math.hypot(lm[i].x - wrist.x, lm[i].y - wrist.y) >
                                               math.hypot(lm[i - 2].x - wrist.x, lm[i - 2].y - wrist.y) for i in [8, 12, 16, 20])

                            pinky_dist = math.hypot((pinky_tip.x - thumb.x) * WIDTH, (pinky_tip.y - thumb.y) * HEIGHT)
                            is_tool_menu_active = (pinky_dist / hand_size < 0.35) if hand_size > 0 else False

                            palm_x, palm_y = int(middle_mcp.x * WIDTH), int(middle_mcp.y * HEIGHT)
                            angle = (math.degrees(math.atan2(-(middle_mcp.y - wrist.y), middle_mcp.x - wrist.x)) + 360) % 360

                            if is_tool_menu_active:
                                tool_idx = min(int((angle % 90) / 30), 2)
                                self.active_tool = ["DRAW", "GRAB", "ERASER"][tool_idx]

                                tool_colors = [(255, 0, 255), (0, 255, 255), (0, 0, 255)]
                                for i, label in enumerate(["D", "G", "E"]):
                                    ox, oy = int(70 * math.cos(math.radians(i * 40 + 30))), int(70 * math.sin(math.radians(i * 40 + 30)))
                                    cv2.circle(frame, (palm_x + ox, palm_y - oy), 25, tool_colors[i], -1)
                                    cv2.putText(frame, label, (palm_x + ox - 8, palm_y - oy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                                    if i == tool_idx: cv2.circle(frame, (palm_x + ox, palm_y - oy), 32, (255, 255, 255), 3)

                            elif is_open_hand:
                                self.colorIndex = min(int((angle % 180) / 45), 3)
                                for i, col in enumerate(self.colors):
                                    ox, oy = int(70 * math.cos(math.radians(i * 90 + 45))), int(70 * math.sin(math.radians(i * 90 + 45)))
                                    cv2.circle(frame, (palm_x + ox, palm_y - oy), 25, col, -1)
                                    if i == self.colorIndex: cv2.circle(frame, (palm_x + ox, palm_y - oy), 32, (255, 255, 255), 3)

                        # 3. INTERACTION HAND (Right Hand)
                        if drawing_hand:
                            lm = drawing_hand.landmark
                            wrist, middle_mcp = lm[0], lm[9]
                            thumb, pointer_tip = lm[4], lm[8]
                            cx, cy = int(pointer_tip.x * WIDTH), int(pointer_tip.y * HEIGHT)

                            if self.prev_pointer != (0, 0):
                                cx, cy = int(0.7 * cx + 0.3 * self.prev_pointer[0]), int(0.7 * cy + 0.3 * self.prev_pointer[1])
                            self.prev_pointer = (cx, cy)

                            hand_size = math.hypot((middle_mcp.x - wrist.x) * WIDTH, (middle_mcp.y - wrist.y) * HEIGHT)
                            pinch_dist_px = math.hypot((pointer_tip.x - thumb.x) * WIDTH, (pointer_tip.y - thumb.y) * HEIGHT)
                            pinch_ratio = pinch_dist_px / hand_size if hand_size > 0 else 1.0

                            if self.active_tool == "DRAW":
                                if pinch_ratio < 0.18:
                                    if self.pinch_ready:
                                        self.is_drawing_locked = not self.is_drawing_locked
                                        self.pinch_ready = False
                                        if not self.is_drawing_locked:
                                            self.all_pts[self.colorIndex].append(deque(maxlen=1024))
                                            self.indexes[self.colorIndex] += 1
                                elif pinch_ratio > 0.28:
                                    self.pinch_ready = True

                                if self.is_drawing_locked:
                                    cv2.circle(frame, (cx, cy), 15, (255, 0, 255), -1)
                                    self.all_pts[self.colorIndex][self.indexes[self.colorIndex]].appendleft((cx, cy))
                                else:
                                    cv2.circle(frame, (cx, cy), 10, (255, 255, 255), 2)

                            elif self.active_tool == "GRAB":
                                if pinch_ratio < 0.25 or (self.grab_locked and pinch_ratio < 0.35):
                                    if not self.grab_locked:
                                        best_stroke, min_d = None, 100
                                        for color_list in self.all_pts:
                                            for stroke in color_list:
                                                for p in stroke:
                                                    d = math.hypot(cx - p[0], cy - p[1])
                                                    if d < min_d:
                                                        min_d, best_stroke = d, stroke
                                        if best_stroke:
                                            self.grab_locked, self.grabbed_stroke, self.grab_anchor = True, best_stroke, (cx, cy)
                                    else:
                                        dx, dy = cx - self.grab_anchor[0], cy - self.grab_anchor[1]
                                        for i in range(len(self.grabbed_stroke)):
                                            p = self.grabbed_stroke[i]
                                            self.grabbed_stroke[i] = (p[0] + dx, p[1] + dy)
                                        self.grab_anchor = (cx, cy)
                                        cv2.circle(frame, (cx, cy), 15, (0, 255, 255), -1)
                                else:
                                    self.grab_locked = False
                                    cv2.circle(frame, (cx, cy), 10, (0, 255, 255), 2)

                            elif self.active_tool == "ERASER":
                                if pinch_ratio < 0.25:
                                    for color_list in self.all_pts:
                                        for stroke in color_list[:]:
                                            if any(math.hypot(cx - p[0], cy - p[1]) < 40 for p in stroke):
                                                color_list.remove(stroke)
                                                color_idx_pos = self.all_pts.index(color_list)
                                                if not color_list: color_list.append(deque(maxlen=1024))
                                                self.indexes[color_idx_pos] = len(color_list) - 1
                                    cv2.circle(frame, (cx, cy), 20, (0, 0, 255), -1)
                                else:
                                    cv2.circle(frame, (cx, cy), 15, (0, 0, 255), 2)
                        else:
                            self.prev_pointer = (0, 0)

                    # 4. CANVAS RENDER
                    for i, color_list in enumerate(self.all_pts):
                        for stroke in color_list:
                            pts = list(stroke)
                            if len(pts) > 2:
                                smooth_pts = get_smooth_curve(pts, iterations=2)
                                cv2.polylines(frame, [np.array(smooth_pts, np.int32)], False, self.colors[i], 4, cv2.LINE_AA)
                            elif len(pts) == 2:
                                cv2.line(frame, pts[0], pts[1], self.colors[i], 4, cv2.LINE_AA)

                cv2.imshow('GestuDrive Pro Engine', frame)

        self.cap.release()
        cv2.destroyAllWindows()


# ===============================================
# PRE-LAUNCH DASHBOARD MENU
# ===============================================
class ModernConfigDashboard:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("GestuDrive Dashboard by NCE")
        self.root.geometry("1080x720")
        self.root.state('zoomed') # Make it fullscreen / maximized on Windows
        self.root.configure(bg="#1E1E2E")
        
        # Style
        self.style = ttk.Style()
        if 'clam' in self.style.theme_names():
            self.style.theme_use('clam')
            
        self.style.configure("TLabel", background="#1E1E2E", foreground="#CDD6F4", font=("Segoe UI", 12))
        self.style.configure("Title.TLabel", font=("Segoe UI", 24, "bold"), foreground="#89B4FA", anchor="center")
        self.style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"), foreground="#F38BA8")
        
        # UI State Variables
        self.var_test_mode = tk.BooleanVar(value=True)
        self.var_training_mode = tk.BooleanVar(value=False)
        self.var_ai_mode = tk.BooleanVar(value=False)
        self.var_ai_test_mode = tk.BooleanVar(value=False)
        
        self.model_file_path = tk.StringVar(value="brain.pkl")
        self.data_file_path = tk.StringVar(value="gestures.csv")
        
        self.build_ui()
        
    def build_toggle(self, parent, text, variable):
        frame = tk.Frame(parent, bg="#1E1E2E")
        frame.pack(fill="x", pady=8, padx=20)
        
        label = ttk.Label(frame, text=text, width=25)
        label.pack(side="left")
        
        btn = tk.Button(frame, font=("Segoe UI", 10, "bold"), width=10, relief="flat", borderwidth=0, cursor="hand2")
        btn.pack(side="right")
        
        def update_btn_style():
            if variable.get():
                btn.config(text="ON", bg="#A6E3A1", fg="#11111B")
            else:
                btn.config(text="OFF", bg="#F38BA8", fg="#11111B")
                
        def on_click():
            variable.set(not variable.get())
            update_btn_style()
            
        btn.config(command=on_click)
        update_btn_style() # Initial set
        
    def build_file_chooser(self, parent, text, variable, file_types):
        frame = tk.Frame(parent, bg="#1E1E2E")
        frame.pack(fill="x", pady=4, padx=20)
        
        label = ttk.Label(frame, text=text, width=15)
        label.pack(side="left")
        
        entry = tk.Entry(frame, textvariable=variable, font=("Segoe UI", 10), bg="#313244", fg="#CDD6F4", relief="flat")
        entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        def browse():
            filepath = filedialog.askopenfilename(defaultextension=file_types[0][1], filetypes=file_types)
            if filepath:
                variable.set(filepath)
                
        btn = tk.Button(frame, text="Browse", font=("Segoe UI", 9, "bold"), bg="#89B4FA", fg="#11111B", relief="flat", command=browse)
        btn.pack(side="right")

    def build_ui(self):
        title = ttk.Label(self.root, text="GestuDrive Engine Config", style="Title.TLabel")
        title.pack(pady=(30, 20), fill="x")

        # Switches Section
        switches_frame = tk.Frame(self.root, bg="#1E1E2E")
        switches_frame.pack(fill="x", pady=10)
        
        ttk.Label(switches_frame, text="System Modes", style="Header.TLabel").pack(anchor="w", padx=20, pady=(0, 10))
        
        self.build_toggle(switches_frame, "Visual Testing Mode (Overlays)", self.var_test_mode)
        self.build_toggle(switches_frame, "Data Training Dashboard", self.var_training_mode)
        self.build_toggle(switches_frame, "Use AI Mode (brain.pkl)", self.var_ai_mode)
        self.build_toggle(switches_frame, "AI Sandbox (No PC Clicks)", self.var_ai_test_mode)

        # File Choosers Section
        file_frame = tk.Frame(self.root, bg="#1E1E2E")
        file_frame.pack(fill="x", pady=10)
        
        ttk.Label(file_frame, text="AI File Paths", style="Header.TLabel").pack(anchor="w", padx=20, pady=(0, 10))
        
        self.build_file_chooser(file_frame, "Model File:", self.model_file_path, [("Pickle Model", "*.pkl"), ("All Files", "*.*")])
        self.build_file_chooser(file_frame, "Dataset File:", self.data_file_path, [("CSV Data", "*.csv"), ("All Files", "*.*")])

        # Sliders Section
        slider_frame = tk.Frame(self.root, bg="#1E1E2E")
        slider_frame.pack(fill="x", pady=20)
        
        ttk.Label(slider_frame, text="Cursor Smoothness", style="Header.TLabel").pack(anchor="w", padx=20, pady=(0, 10))
        
        self.smoothness_val = tk.IntVar(value=7)
        slider_inner = tk.Frame(slider_frame, bg="#1E1E2E")
        slider_inner.pack(fill="x", padx=20)
        
        ttk.Label(slider_inner, text="Instant").pack(side="left")
        
        # TK Scale for better sliding looks
        self.slider = tk.Scale(slider_inner, from_=1, to=15, orient="horizontal", 
                               variable=self.smoothness_val, bg="#1E1E2E", fg="#CDD6F4", 
                               highlightthickness=0, troughcolor="#313244", activebackground="#89B4FA",
                               sliderrelief="flat", length=300)
        self.slider.pack(side="left", padx=10)
        ttk.Label(slider_inner, text="Smooth").pack(side="right")

        # Resolution Dropdown
        res_frame = tk.Frame(self.root, bg="#1E1E2E")
        res_frame.pack(fill="x", pady=10)
        
        ttk.Label(res_frame, text="Camera Definition", style="Header.TLabel").pack(anchor="w", padx=20, pady=(0, 10))
        
        combo_frame = tk.Frame(res_frame, bg="#1E1E2E")
        combo_frame.pack(fill="x", padx=20)
        
        ttk.Label(combo_frame, text="Resolution Limit:").pack(side="left")
        resolutions = ["640x480", "800x600", "1280x720", "1920x1080"]
        self.res_var = tk.StringVar(value="1280x720")
        
        res_combo = ttk.Combobox(combo_frame, textvariable=self.res_var, values=resolutions, state="readonly", width=15, font=("Segoe UI", 11))
        res_combo.pack(side="left", padx=20)
        
        # Setup Launch Buttons
        btn_frame = tk.Frame(self.root, bg="#1E1E2E")
        btn_frame.pack(side="bottom", fill="x", pady=40, padx=30)
        
        def create_modern_button(parent, text, bg_col, hover_col, command_fn):
            outer = tk.Frame(parent, bg="#1E1E2E", pady=8)
            outer.pack(fill="x")
            
            btn = tk.Button(outer, text=text, font=("Segoe UI", 14, "bold"), 
                            bg=bg_col, fg="#11111B", activebackground=hover_col, activeforeground="#11111B",
                            relief="flat", borderwidth=0, pady=12, cursor="hand2", command=command_fn)
            btn.pack(fill="x", ipadx=5, ipady=5)
            
            # Hover animations
            btn.bind("<Enter>", lambda e, b=btn, c=hover_col: b.config(bg=c))
            btn.bind("<Leave>", lambda e, b=btn, c=bg_col: b.config(bg=c))
            return btn

        def start_engine(mode, event=None):
            t_mode = self.var_test_mode.get()
            tr_mode = self.var_training_mode.get()
            a_mode = self.var_ai_mode.get()
            at_mode = self.var_ai_test_mode.get()
            s_val = self.smoothness_val.get()
            res = self.res_var.get()
            m_file = self.model_file_path.get()
            d_file = self.data_file_path.get()
            
            self.root.destroy()
            
            # Start Controller
            controller = GestureController(t_mode, tr_mode, a_mode, at_mode, s_val, res, mode, m_file, d_file)
            controller.start()
            
        create_modern_button(btn_frame, "START GESTURE MODE", "#89B4FA", "#74C7EC", lambda: start_engine("CONTROL"))
        create_modern_button(btn_frame, "START CANVAS MODE", "#CBA6F7", "#F5C2E7", lambda: start_engine("CANVAS"))
        
        # Bind the Enter key to launch the Control Mode
        self.root.bind('<Return>', lambda event: start_engine("CONTROL"))

if __name__ == "__main__":
    app = ModernConfigDashboard()
    app.root.mainloop()