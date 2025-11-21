import cv2               # OpenCV library: used for camera input, image processing, and drawing on images
import time              # Standard Python library: used to calculate FPS (frames per second)
from ultralytics import YOLO   # YOLO object detection model library from Ultralytics




def main():
  # 1) Load COCO-pretrained YOLOv8 model
  model = YOLO("yolov8n.pt")      # you can change to yolov8s.pt, m, l, x




  # 2) Train on your CVAT → YOLO dataset
  model.train(
      data="datasets//data.yaml",  # path to your data.yaml
      epochs=50,
      imgsz=640,
      batch=16,
      device="cpu",   # "0" = first GPU, "cpu" = CPU only


      # ---- Data augmentation options ----
      augment=True,  # turn on augmentation (already True by default, but explicit)


      # Geometric transforms
      degrees=10.0,  # random rotation ±10°
      translate=0.1,  # random translation up to 10% of image size
      scale=0.5,  # random scaling gain (0.5 ~ reasonable for small objects)
      shear=2.0,  # small shear


      # Flips
      flipud=0.0,  # vertical flip (0.0 = off, coins usually don’t need it)
      fliplr=0.5,  # horizontal flip with 50% probability


      # Advanced augmentations
      mosaic=1.0,  # enable mosaic (mix 4 images); useful for small objects
      mixup=0.1,  # mixup 10% of the time (can help generalization)


  )
  # 3) The best model is automatically saved here by Ultralytics:
  # runs/detect/train/weights/best.pt
  print("Training finished. Check: runs/detect/train/weights/best.pt")




if __name__ == "__main__":
  main()



"""
# ----------------------------------------------------------
# Function: start_camera
# Purpose: Starts the webcam, runs YOLO object detection,
#          draws bounding boxes, shows FPS and object counts,
#          and closes when 'q' is pressed.
# ----------------------------------------------------------
def start_camera():
   # Load a pretrained YOLO model
   # "yolov8n.pt" is the Nano version: fast and lightweight
   # The first time you run this, it will download the model automatically
   model = YOLO("yolov8n.pt")


   # Open the default webcam (0 = default camera)
   # If you have multiple cameras, you can change 0 -> 1, 2, etc.
   cap = cv2.VideoCapture(0)


   # Check if the camera opened successfully
   # If not, print an error and exit this function
   if not cap.isOpened():
       print("Error: could not open camera.")
       return


   print("Camera started! Press 'q' in the window to quit.")


   # Variable to store the timestamp of the previous frame
   # Used to calculate FPS (frames per second)
   prev_time = 0


   # Main camera loop
   # This loop runs until the user presses 'q'
   while True:
       # Read a frame from the webcam
       # 'ok' is True if reading was successful
       # 'frame' is the actual image captured
       ok, frame = cap.read()
       if not ok:
           print("Error: could not read frame from camera.")
           break  # Exit the loop if frame reading fails


       # ------------------------------------------------------
       # Run YOLO object detection on the frame
       # conf=0.5 means minimum confidence of 50% for detections
       # verbose=False hides YOLO's console output
       # ------------------------------------------------------
       results = model(frame, conf=0.5, verbose=False)


       # Draw bounding boxes, labels, and confidence on the frame
       # results[0].plot() returns a copy of the frame with YOLO annotations
       annotated_frame = results[0].plot()


       # ------------------------------------------------------
       # Count all detected objects in the frame
       # results[0].boxes = list of all detected bounding boxes
       # len(...) gives the total number of objects
       # ------------------------------------------------------
       detections = results[0].boxes
       count = len(detections)


       # ------------------------------------------------------
       # Display the number of detected objects on the frame
       # cv2.putText(image, text, position, font, size, color, thickness, lineType)
       # ------------------------------------------------------
       cv2.putText(
           annotated_frame,               # Image to draw text on
           f"Objects: {count}",           # Text content
           (10, 30),                      # Position (x, y) in pixels
           cv2.FONT_HERSHEY_SIMPLEX,      # Font type
           1.0,                           # Font size (scale)
           (0, 255, 0),                   # Color in BGR (Green)
           2,                             # Thickness of the text
           cv2.LINE_AA                    # Anti-aliased line for smoother text
       )

       # ------------------------------------------------------
       # FPS (Frames Per Second) calculation
       # Measures how fast the program is processing frames
       # ------------------------------------------------------
       current_time = time.time()  # Current timestamp in seconds
       fps = 1 / (current_time - prev_time) if prev_time > 0 else 0  # Calculate FPS
       prev_time = current_time  # Update prev_time for next frame


       # Display FPS on the frame
       cv2.putText(
           annotated_frame,
           f"FPS: {fps:.1f}",             # Show one decimal (e.g., 29.4)
           (10, 60),                       # Position on screen
           cv2.FONT_HERSHEY_SIMPLEX,
           1.0,
           (0, 255, 255),                  # Yellow color
           2,
           cv2.LINE_AA
       )


       # Show the annotated frame in a window
       cv2.imshow("YOLO - Real-time detection", annotated_frame)


       # Check if the user pressed 'q' to quit
       # cv2.waitKey(1) waits 1 millisecond for a key press
       # & 0xFF ensures compatibility across platforms
       if cv2.waitKey(1) & 0xFF == ord('q'):
           break  # Exit the loop

   # ------------------------------------------------------
   # Release the webcam and close all OpenCV windows
   # Always do this to free system resources
   # ------------------------------------------------------
   cap.release()
   cv2.destroyAllWindows()

# ----------------------------------------------------------
# Function: main_menu
# Purpose: Provides a text-based menu so the camera only
#          starts when the user chooses it.
# ----------------------------------------------------------
def main_menu():
   while True:
       print("\n=== YOLO Camera Menu ===")
       print("1. Start Camera / YOLO")
       print("2. Exit")
       choice = input("Select an option: ")  # Wait for user input


       # If user selects option 1, start the camera loop
       if choice == "1":
           start_camera()  # Camera runs only after selection


       # If user selects option 2, exit the program
       elif choice == "2":
           print("Exiting program...")
           break


       # Handle invalid input
       else:
           print("Invalid choice. Please enter 1 or 2.")


# ----------------------------------------------------------
# Entry point of the program
# Ensures that main_menu() runs only when the script is executed directly
# and not imported as a module in another script
# ----------------------------------------------------------
if __name__ == "__main__":
   main_menu()
"""
# VARIABLES
"""
age = 19
salary = 410

# displaying variables
print(age)
print(salary)

# simple loop example
for letter in "AI Detection":
  if letter == "e":
      break
  print(letter)

import cv2      #install opencv-python
import matplotlib.pyplot as plt
import numpy as np

# Read with OpenCV (BGR)
bgr = cv2.imread("samples/astronaut.png", cv2.IMREAD_COLOR)

print(type(bgr), bgr.dtype, bgr.shape)

# Show original (convert BGR -> RGB for Matplotlib)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
plt.imshow(rgb)
plt.axis("off")
plt.show()

# Split channels (B, G, R in OpenCV)
B, G, R = cv2.split(bgr)

# Build color-only images in BGR space
zeros = np.zeros_like(B)
only_red_bgr   = cv2.merge([zeros, zeros, R])
only_green_bgr = cv2.merge([zeros, G, zeros])
only_blue_bgr  = cv2.merge([B, zeros, zeros])

# Convert each to RGB for Matplotlib display
only_red_rgb   = cv2.cvtColor(only_red_bgr,   cv2.COLOR_BGR2RGB)
only_green_rgb = cv2.cvtColor(only_green_bgr, cv2.COLOR_BGR2RGB)
only_blue_rgb  = cv2.cvtColor(only_blue_bgr,  cv2.COLOR_BGR2RGB)

plt.imshow(only_red_rgb)
plt.show()

plt.imshow(only_green_rgb)
plt.show()

plt.imshow(only_blue_rgb)
plt.show()
"""
