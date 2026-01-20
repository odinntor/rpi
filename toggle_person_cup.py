#!/usr/bin/env python3
# YOLO detection script on Picamera/USB cam with GPIO outputs for:
# - Person in a defined box (turns ON/OFF after sustained detections)
# - Cup detected anywhere in frame (turns ON/OFF after sustained detections)

import os
import sys
import time
import gpiozero

import cv2
import numpy as np
from ultralytics import YOLO

### Set user-defined parameters and program parameters

# User-defined parameters
model_path = 'yolo11n_ncnn_model'   # Path to model file or folder
cam_source = 'usb0'                # Options: 'usb0' for USB camera, 'picamera0' for Picamera
min_thresh = 0.5                   # Minimum detection threshold
resW, resH = 1280, 720             # Resolution to run camera at
record = False                     # Enables recording if True

# Program parameters
# Person output GPIO (BCM numbering in gpiozero)
person_gpio_pin = 14

# Cup output GPIO (BCM numbering in gpiozero)
cup_gpio_pin = 15                  # Change to the BCM pin you want

# Person box coordinates where we want to look for a person.
# If a person is present in this box for enough frames, toggle GPIO to turn light on.
pbox_xmin = 540
pbox_ymin = 160
pbox_xmax = 760
pbox_ymax = 450

# Person logic thresholds
person_frames_on = 8               # Frames needed before turning ON
person_frames_max = 8              # Max cap for counter (keeps color intensity bounded)

# Cup logic thresholds (debounce / hysteresis via frames)
cup_frames_on = 3                  # Frames needed before turning ON
cup_frames_max = 5                 # Max cap for counter

# Set detection bounding box colors (using the Tableu 10 color scheme)
bbox_colors = [
    (164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106),
    (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)
]

### Initialize YOLO model, GPIO, and camera

# Set up Raspberry Pi GPIO
person_out = gpiozero.LED(person_gpio_pin)
cup_out = gpiozero.LED(cup_gpio_pin)

# Check if model file exists and is valid
if not os.path.exists(model_path):
    print('ERROR: Model path is invalid or model was not found.')
    sys.exit(1)

# Load the model into memory and get label map
model = YOLO(model_path, task='detect')
labels = model.names

# Set up recording
if record:
    record_name = 'demo6.avi'
    record_fps = 5
    recorder = cv2.VideoWriter(
        record_name,
        cv2.VideoWriter_fourcc(*'MJPG'),
        record_fps,
        (resW, resH)
    )

# Initialize Picamera or USB camera depending on user input
if 'usb' in cam_source:
    cam_type = 'usb'
    cam_idx = int(cam_source[3:])
    cam = cv2.VideoCapture(cam_idx)
    cam.set(3, resW)
    cam.set(4, resH)

elif 'picamera' in cam_source:
    from picamera2 import Picamera2
    cam_type = 'picamera'
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"format": 'XRGB8888', "size": (resW, resH)}))
    cam.start()

else:
    print('Invalid input for cam_source variable! Use "usb0" or "picamera0". Exiting program.')
    sys.exit(1)

# Initialize frame rate variables
avg_frame_rate = 0.0
frame_rate_buffer = []
fps_avg_len = 200

# Initialize control and status variables
consecutive_detections = 0
person_gpio_state = 0

cup_consecutive = 0
cup_gpio_state = 0

### Begin main inference loop
try:
    while True:
        t_start = time.perf_counter()

        # Grab frame from USB camera or Picamera (depending on user selection)
        if cam_type == 'usb':
            ret, frame = cam.read()
            if not ret:
                frame = None
        else:
            frame_bgra = cam.capture_array()
            frame = cv2.cvtColor(np.copy(frame_bgra), cv2.COLOR_BGRA2BGR)  # Remove alpha channel

        # Check to make sure frame was received
        if frame is None:
            print('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')
            break

        ### Run inference on frame and parse detections

        # Run inference on frame with tracking enabled (tracking helps objects be consistently detected in each frame)
        results = model.track(frame, verbose=False)

        # Extract results
        detections = results[0].boxes

        # Initialize array to hold locations of "person" detections
        person_locations = []

        # Track whether cup was detected this frame
        cup_detected_this_frame = False

        # Go through each detection and get bbox coords, confidence, and class
        for i in range(len(detections)):
            # Get bounding box coordinates
            xyxy_tensor = detections[i].xyxy.cpu()      # Detections in Tensor format in CPU memory
            xyxy = xyxy_tensor.numpy().squeeze()        # Convert tensors to Numpy array
            xmin, ymin, xmax, ymax = xyxy.astype(int)   # Extract individual coordinates and convert to int

            # Calculate center coordinates from xyxy coordinates
            cx = int((xmin + xmax) / 2)
            cy = int((ymin + ymax) / 2)

            # Get bounding box class ID and name
            classidx = int(detections[i].cls.item())
            classname = labels[classidx]

            # Get bounding box confidence
            conf = detections[i].conf.item()

            # Draw box if confidence threshold is high enough
            if conf > min_thresh:
                color = bbox_colors[classidx % 10]
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)

                label = f'{classname}: {int(conf * 100)}%'
                labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                label_ymin = max(ymin, labelSize[1] + 10)
                cv2.rectangle(
                    frame,
                    (xmin, label_ymin - labelSize[1] - 10),
                    (xmin + labelSize[0], label_ymin + baseLine - 10),
                    color,
                    cv2.FILLED
                )
                cv2.putText(frame, label, (xmin, label_ymin - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                # If this object is a person, append their coordinates to running list of person detections
                if classname == 'person':
                    person_locations.append([cx, cy])
                    # Draw a circle there too (and make it change color based on number of consecutive detections)
                    color_intensity = 30 * consecutive_detections
                    cv2.circle(frame, (cx, cy), 7, (0, color_intensity, color_intensity), -1)

                # If this object is a cup, mark it as detected this frame
                # NOTE: COCO label is typically 'cup'. If your model uses 'mug', change this check.
                if classname == 'cup':
                    cup_detected_this_frame = True

        ### Logic to trigger PERSON GPIO change

        # Initialize flag to indicate whether person is in the desired location this frame
        person_in_pbox = False

        # Go through person detections to check if any are within desired box location
        for person_xy in person_locations:
            person_cx, person_cy = person_xy

            # Check if the person's center coords are within the box
            if (person_cx > pbox_xmin) and (person_cx < pbox_xmax) and (person_cy > pbox_ymin) and (person_cy < pbox_ymax):
                person_in_pbox = True

        # Update consecutive detection count
        if person_in_pbox:
            consecutive_detections = min(person_frames_max, consecutive_detections + 1)
        else:
            consecutive_detections = max(0, consecutive_detections - 1)

        # Turn person GPIO on/off with hysteresis
        if consecutive_detections >= person_frames_on and person_gpio_state == 0:
            person_gpio_state = 1
            person_out.on()

        if consecutive_detections <= 0 and person_gpio_state == 1:
            person_gpio_state = 0
            person_out.off()

        ### Logic to trigger CUP GPIO change (sustained detections)

        if cup_detected_this_frame:
            cup_consecutive = min(cup_frames_max, cup_consecutive + 1)
        else:
            cup_consecutive = max(0, cup_consecutive - 1)

        if cup_consecutive >= cup_frames_on and cup_gpio_state == 0:
            cup_gpio_state = 1
            cup_out.on()

        if cup_consecutive <= 0 and cup_gpio_state == 1:
            cup_gpio_state = 0
            cup_out.off()

        ### Display results

        # Draw framerate
        cv2.putText(frame, f'FPS: {avg_frame_rate:0.2f}', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # Draw rectangle around the detection box where we are looking for a person
        cv2.rectangle(frame, (pbox_xmin, pbox_ymin), (pbox_xmax, pbox_ymax), (0, 255, 255), 2)

        # Draw PERSON GPIO status on frame
        if person_gpio_state == 0:
            cv2.putText(frame, 'Person output: OFF.', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        else:
            cv2.putText(frame, 'Person detected in box: ON.', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
            cv2.putText(frame, 'Person detected in box: ON.', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Draw CUP GPIO status on frame
        if cup_gpio_state == 0:
            cv2.putText(frame, 'Cup output: OFF.', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        else:
            cv2.putText(frame, 'Cup detected: ON.', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
            cv2.putText(frame, 'Cup detected: ON.', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Display detection results
        cv2.imshow('YOLO detection results', frame)
        if record:
            recorder.write(frame)

        # Wait 5ms before moving to next frame and check for user keypress
        key = cv2.waitKey(5)

        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('s') or key == ord('S'):
            cv2.waitKey()
        elif key == ord('p') or key == ord('P'):
            cv2.imwrite('capture.png', frame)

        # Calculate FPS for this frame
        t_stop = time.perf_counter()
        frame_rate_calc = float(1 / (t_stop - t_start))

        # Append FPS result to buffer (for finding average FPS over multiple frames)
        if len(frame_rate_buffer) >= fps_avg_len:
            frame_rate_buffer.pop(0)
        frame_rate_buffer.append(frame_rate_calc)

        # Calculate average FPS for past frames
        avg_frame_rate = float(np.mean(frame_rate_buffer))

finally:
    # Clean up
    try:
        person_out.off()
        cup_out.off()
    except Exception:
        pass

    print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
    if record:
        try:
            recorder.release()
        except Exception:
            pass
    if cam_type == 'usb':
        try:
            cam.release()
        except Exception:
            pass
    elif cam_type == 'picamera':
        try:
            cam.stop()
        except Exception:
            pass
    cv2.destroyAllWindows()
