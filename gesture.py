import cv2
import mediapipe as mp
import random

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

# Rock-Paper-Scissors logic
def classify_gesture(landmarks):
    # Finger tip and PIP joint indices
    tips = [4, 8, 12, 16, 20]     # Thumb, Index, Middle, Ring, Pinky tip
    dips = [3, 6, 10, 14, 18]     # Joint just below tip (for fold detection)

    fingers_up = []
    for tip, dip in zip(tips, dips):
        # For thumb: compare x-coordinate (for right hand orientation)
        if tip == 4:
            # Thumb is extended if tip x > dip x (for right hand)
            if landmarks[tip].x > landmarks[dip].x:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
        else:
            # Other fingers: extended if tip y < dip y (lower y is higher on screen)
            if landmarks[tip].y < landmarks[dip].y:
                fingers_up.append(1)
            else:
                fingers_up.append(0)

    # Classify based on finger pattern
    if fingers_up == [0,0,0,0,0]:
        return "ROCK"
    elif fingers_up == [1,1,1,1,1]:
        return "PAPER"
    elif fingers_up == [0,1,1,0,0]:  # index+middle up
        return "SCISSORS"
    elif fingers_up == [1,0,0,0,0]:  # thumb only
        return "THUMBS_UP"
    else:
        return "UNKNOWN"

# Main loop
cap = cv2.VideoCapture(0)
print("Press 'q' to quit. Show your hand to the camera.")

while True:
    success, frame = cap.read()
    if not success:
        break

    # Flip horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    gesture = "None"
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture = classify_gesture(hand_landmarks.landmark)

    # Display gesture and computer's choice (for Rock-Paper-Scissors)
    if gesture in ["ROCK", "PAPER", "SCISSORS"]:
        computer = random.choice(["ROCK", "PAPER", "SCISSORS"])
        # Winner logic
        if gesture == computer:
            result_text = "Tie!"
        elif (gesture == "ROCK" and computer == "SCISSORS") or \
             (gesture == "SCISSORS" and computer == "PAPER") or \
             (gesture == "PAPER" and computer == "ROCK"):
            result_text = "You win!"
        else:
            result_text = "You lose!"
        cv2.putText(frame, f"You: {gesture}  PC: {computer}  {result_text}",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    else:
        cv2.putText(frame, f"Gesture: {gesture}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Hand Gesture Recognizer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
