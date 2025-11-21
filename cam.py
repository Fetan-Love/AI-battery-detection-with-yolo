"""
Simple example for using YOLO model for object detection
Dependencies
   - OpenCV-python
   - ultralytics
"""
import time              # Standard Python library: used to calculate FPS (frames per second)
import cv2
from ultralytics import YOLO


def main():


   # Load a pretrained YOLO model
   # You can use yolov8n.pt, yolov8s.pt, etc.
   # model = YOLO("yolov8n.pt")  # Ultralytics will download it automatically the first time
   model = YOLO("runs/detect/train2/weights/best.pt")


   # Open the webcam (0 = default camera)
   cap = cv2.VideoCapture(0)


   # Returns from the main function if camera not found
   if not cap.isOpened():
       print("Error: could not open camera.")
       return


   # Console information for the user
   print("Press 'q' to quit.")

   # Variable to store the timestamp of the previous frame
   # Used to calculate FPS (frames per second)
   prev_time = 0

   mode = 'A'  # A = all colors (default)

   while True:


       # Reads one frame
       ok, frame = cap.read()

       # Checks for error
       if not ok:
           print("Error: could not read frame from camera.")
           break


       # Run YOLO on the frame
       # conf=0.5 means minimum confidence of 50% (you can adjust it)
       results = model(frame, conf=0.35, verbose=False)


       # Draw bounding boxes, labels, etc. on the frame
       annotated_frame = results[0].plot()  # returns BGR image with annotations (OK for OpenCV)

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

       # Apply color filter based on mode
       filtered_frame = annotated_frame.copy()

       if mode == 'R':
           filtered_frame[:, :, 0] = 0  # remove Blue
           filtered_frame[:, :, 1] = 0  # remove Green

       elif mode == 'G':
           filtered_frame[:, :, 0] = 0  # remove Blue
           filtered_frame[:, :, 2] = 0  # remove Red

       elif mode == 'B':
           filtered_frame[:, :, 1] = 0  # remove Green
           filtered_frame[:, :, 2] = 0  # remove Red

       # mode 'A' = all colors → leave frame unchanged

       # Show the annotated frame
       cv2.imshow("YOLO - Real-time detection", filtered_frame)

       key = cv2.waitKey(1) & 0xFF

       # Color filter controls
       if key == ord('r'):
           mode = 'R'
           print("Filter: RED only")
       elif key == ord('g'):
           mode = 'G'
           print("Filter: GREEN only")
       elif key == ord('b'):
           mode = 'B'
           print("Filter: BLUE only")
       elif key == ord('a'):
           mode = 'A'
           print("Filter: ALL colors")

       # Screenshot
       if key == ord('s'):
           filename = f"screenshot_{int(time.time())}.jpg"
           cv2.imwrite(filename, filtered_frame)
           print(f"Screenshot saved: {filename}")

       # Quit program
       if key == ord('q'):
           break

   # Cleanup
   cap.release()
   cv2.destroyAllWindows()




if __name__ == "__main__":
   main()

