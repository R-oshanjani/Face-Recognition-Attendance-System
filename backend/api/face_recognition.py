import os
import cv2
import pickle
import numpy as np
import threading
import time
from django.conf import settings
from django.utils import timezone
from django.db import close_old_connections

# Try to import DeepFace, fallback gracefully if not installed yet
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("Warning: DeepFace is not installed. Face recognition will run in simulation mode.")

DATASET_DIR = os.path.join(settings.BASE_DIR, '..', 'dataset')
EMBEDDINGS_DIR = os.path.join(settings.BASE_DIR, '..', 'embeddings')
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, 'embeddings.pkl')

# Ensure directories exist
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

# Thread control for active attendance camera
camera_thread = None
camera_running = False
camera_stop_event = threading.Event()

def load_embeddings():
    """Load the embeddings dictionary from the pkl file."""
    if os.path.exists(EMBEDDINGS_FILE):
        try:
            with open(EMBEDDINGS_FILE, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, dict):
                    return data
        except Exception as e:
            print(f"Error loading embeddings file: {e}")
    return {}

def save_embeddings(embeddings_dict):
    """Save the embeddings dictionary to the pkl file."""
    try:
        with open(EMBEDDINGS_FILE, 'wb') as f:
            pickle.dump(embeddings_dict, f)
        print("Embeddings saved successfully.")
        return True
    except Exception as e:
        print(f"Error saving embeddings: {e}")
        return False

def get_face_embedding(img):
    """
    Get 128-d or 2048-d FaceNet embedding for a face image.
    Accepts path or numpy array (image).
    """
    if not DEEPFACE_AVAILABLE:
        # Simulation mode: return dummy embedding
        return list(np.random.rand(128))
    
    try:
        # Use Facenet model (128-dimensional default, or Facenet2048)
        representations = DeepFace.represent(
            img_path=img,
            model_name="Facenet",
            enforce_detection=False
        )
        if representations and len(representations) > 0:
            return representations[0]["embedding"]
    except Exception as e:
        print(f"Error extracting embedding: {e}")
    return None

def cosine_similarity(v1, v2):
    """Calculate cosine similarity between two vectors."""
    v1 = np.array(v1)
    v2 = np.array(v2)
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

def capture_registration_images(employee_name, employee_id, num_images=10):
    """
    Opens the webcam to capture multiple face images of an employee.
    Saves cropped faces to dataset/employee_name/ and extracts embeddings.
    """
    # Create employee-specific dataset folder
    emp_dataset_dir = os.path.join(DATASET_DIR, f"{employee_id}_{employee_name}")
    os.makedirs(emp_dataset_dir, exist_ok=True)
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam for registration.")
        return False, "Could not open webcam. Make sure it is connected and not in use."
    
    saved_count = 0
    saved_paths = []
    
    print(f"Starting face registration for {employee_name}...")
    
    # We will try to capture frames
    start_time = time.time()
    last_capture_time = 0
    
    while saved_count < num_images:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Display instructions
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Registering: {employee_name}", (30, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        cv2.putText(display_frame, f"Captured: {saved_count}/{num_images} faces", (30, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display_frame, "Look directly at the camera and expression naturally", (30, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display_frame, "Press 'q' to abort registration", (30, 450), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    
        for (x, y, w, h) in faces:
            # Draw box around face
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Capture a frame every 0.8 seconds to get different angles/expressions
            current_time = time.time()
            if current_time - last_capture_time > 0.8 and saved_count < num_images:
                face_crop = frame[y:y+h, x:x+w]
                # Resize to standard size
                face_crop_resized = cv2.resize(face_crop, (200, 200))
                
                img_name = f"face_{saved_count + 1}.jpg"
                img_path = os.path.join(emp_dataset_dir, img_name)
                cv2.imwrite(img_path, face_crop_resized)
                
                saved_paths.append(img_path)
                saved_count += 1
                last_capture_time = current_time
                print(f"Captured {saved_count}/{num_images}: {img_path}")
                
        cv2.imshow("Employee Face Registration", display_frame)
        
        # Wait 1ms, check if user quits
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Registration aborted by user.")
            break
            
        # Timeout after 30 seconds to prevent infinite loop
        if time.time() - start_time > 45:
            print("Registration timed out.")
            break
            
    cap.release()
    cv2.destroyAllWindows()
    
    if saved_count < num_images:
        # Clean up directory if failed
        return False, f"Registration aborted or timed out. Only captured {saved_count}/{num_images} images."
        
    # Generate and store embeddings
    print("Generating embeddings...")
    embeddings_dict = load_embeddings()
    emp_embeddings = []
    
    for path in saved_paths:
        emb = get_face_embedding(path)
        if emb is not None:
            emp_embeddings.append(emb)
            
    if len(emp_embeddings) == 0:
        return False, "Failed to extract embeddings from captured faces. Make sure the lighting is good."
        
    embeddings_dict[str(employee_id)] = emp_embeddings
    save_embeddings(embeddings_dict)
    
    # Return the first saved image path relative to media directory to save in DB
    relative_img_path = f"employees/{employee_id}_{employee_name}/face_1.jpg"
    
    # Let's copy it to media/employees/ directory
    media_emp_dir = os.path.join(settings.MEDIA_ROOT, 'employees')
    os.makedirs(media_emp_dir, exist_ok=True)
    
    dest_path = os.path.join(settings.MEDIA_ROOT, f"employees/{employee_id}_{employee_name}_face_1.jpg")
    try:
        # Save a copy to the media root so Django can serve it
        first_face = cv2.imread(saved_paths[0])
        cv2.imwrite(dest_path, first_face)
        relative_img_path = f"employees/{employee_id}_{employee_name}_face_1.jpg"
    except Exception as e:
        print(f"Could not copy face image to media root: {e}")
        
    return True, relative_img_path

class AttendanceCameraThread(threading.Thread):
    def __init__(self, threshold=0.55):
        super().__init__()
        self.threshold = threshold
        self.daemon = True
        
    def run(self):
        global camera_running
        camera_running = True
        
        # Import models inside the thread to avoid premature loading issues
        from .models import Employee, Attendance
        
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam for attendance.")
            camera_running = False
            return
            
        print("Attendance Camera started.")
        embeddings_dict = load_embeddings()
        
        # Keep track of recently marked employees to avoid redundant DB queries and spamming logs
        # maps employee_id -> timestamp of last marked attendance in this session
        marked_recently = {}
        
        while not camera_stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.03)
                continue
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            display_frame = frame.copy()
            cv2.putText(display_frame, "LIVE Attendance Camera", (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, "Press 'q' or click 'Stop Camera' to close", (20, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
            for (x, y, w, h) in faces:
                face_crop = frame[y:y+h, x:x+w]
                
                # Draw box
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                
                # Call representation
                emb = get_face_embedding(face_crop)
                
                matched_id = None
                max_sim = -1.0
                
                if emb is not None and len(embeddings_dict) > 0:
                    # Compare with all registered embeddings
                    for emp_id, emp_embs in embeddings_dict.items():
                        for saved_emb in emp_embs:
                            sim = cosine_similarity(emb, saved_emb)
                            if sim > max_sim:
                                max_sim = sim
                                matched_id = emp_id
                                
                # Check if match exceeds threshold
                if matched_id is not None and max_sim >= self.threshold:
                    color = (0, 255, 0) # Green box for success
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                    
                    # Fetch employee details from DB
                    try:
                        close_old_connections()
                        employee = Employee.objects.get(id=int(matched_id))
                        name = employee.name
                        
                        # Mark Attendance
                        today = timezone.now().date()
                        # Avoid checking DB repeatedly if marked within last 30 seconds
                        now_ts = time.time()
                        last_marked = marked_recently.get(employee.id, 0)
                        
                        if now_ts - last_marked > 10: # Throttle logs/db writes to once every 10 seconds per person
                            if not Attendance.objects.filter(employee=employee, time__date=today).exists():
                                Attendance.objects.create(employee=employee)
                                print(f"Attendance marked for: {name} (Similarity: {max_sim:.2f})")
                            marked_recently[employee.id] = now_ts
                            
                        cv2.putText(display_frame, f"{name} ({max_sim:.2f})", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                                    
                    except Employee.DoesNotExist:
                        cv2.putText(display_frame, f"ID: {matched_id} (No DB Rec)", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                    except Exception as ex:
                        print(f"Error retrieving employee: {ex}")
                else:
                    color = (0, 0, 255) # Red box for unknown
                    cv2.putText(display_frame, "Unknown", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                                
            cv2.imshow("Attendance System - Webcam", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
        camera_running = False
        print("Attendance Camera stopped.")

def start_attendance_camera():
    """Starts the real-time attendance camera in a background thread."""
    global camera_thread, camera_running, camera_stop_event
    if camera_running:
        return False, "Camera is already running."
        
    camera_stop_event.clear()
    camera_thread = AttendanceCameraThread()
    camera_thread.start()
    return True, "Camera started successfully."

def stop_attendance_camera():
    """Stops the running attendance camera thread."""
    global camera_running, camera_stop_event
    if not camera_running:
        return False, "Camera is not running."
        
    camera_stop_event.set()
    return True, "Stop signal sent to camera."
