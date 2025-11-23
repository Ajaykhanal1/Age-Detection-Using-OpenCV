import cv2   # Import OpenCV library for computer vision tasks

# Load face detection model (pre-trained using Haar Cascade classifier)
# This file contains data to detect faces in an image
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Load age detection model
# 'age_deploy.prototxt' -> Defines the structure of the neural network
# 'age_net.caffemodel'  -> Pre-trained weights (actual learned data)
age_net = cv2.dnn.readNetFromCaffe(
    'age_deploy.prototxt',
    'age_net.caffemodel'
)

# List of age ranges that the model can predict
AGE_LIST = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
            '(25-32)', '(38-43)', '(48-53)', '(60-100)']

# Start webcam (0 = default camera)
video_capture = cv2.VideoCapture(0)

while True:
    # Read frame from webcam
    ret, frame = video_capture.read()
    
    # If no frame is read, exit the loop
    if not ret:
        break

    # Convert the frame to grayscale (needed for face detection)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale image
    # Parameters:
    # 1.1 -> Scale factor to reduce image size per step
    # 5   -> Minimum number of detections to confirm a face
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    # Process each detected face
    for (x, y, w, h) in faces:
        # Crop the face region from the original frame
        face_img = frame[y:y+h, x:x+w]

        # Convert face image into a "blob"
        # blobFromImage does:
        # - Resize image to 227x227
        # - Normalize pixel values using mean subtraction
        # - Converts image format suitable for deep learning model
        blob = cv2.dnn.blobFromImage(
            face_img,                 # Input face image
            1.0,                      # Scale factor
            (227, 227),               # Model input size
            (78.4263377603, 87.7689143744, 114.895847746),  # Mean values
            swapRB=False              # Do not change color channels
        )

        # Set blob as input to the age prediction model
        age_net.setInput(blob)

        # Get prediction results (probabilities of each age group)
        age_preds = age_net.forward()

        # Choose age group with highest probability
        age = AGE_LIST[age_preds[0].argmax()]

        # Draw rectangle around detected face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Display predicted age above the rectangle
        # Arguments:
        # (x, y-10) -> Position above the face
        # FONT_HERSHEY_SIMPLEX -> Standard font
        # 0.8 -> Font size
        # (0, 255, 255) -> Yellow color (BGR format)
        # 2 -> Thickness
        cv2.putText(frame, f"Age: {age}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Show the output window
    cv2.imshow("Age Detector", frame)

    # If the user presses 'q', exit the loop
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Release webcam and close windows
video_capture.release()
cv2.destroyAllWindows()
