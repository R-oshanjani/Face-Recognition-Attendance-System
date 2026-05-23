# AuraFace: AI-Powered Face Recognition Attendance System

AuraFace is a complete, company-level face recognition attendance solution designed with a modern decoupled architecture. It utilizes a **Django REST Framework (DRF)** backend server and a **React.js** glassmorphic dashboard client.

Under the hood, it uses **OpenCV** to access local webcams and **DeepFace (FaceNet model)** to extract 128-dimensional facial embeddings, matching records instantly using cosine similarity metrics.

---

## 📂 Folder Structure

```text
face_attendance_system/
│
├── backend/                  # Django REST Framework backend
│   ├── attendance_system/    # Settings and routing configuration
│   ├── api/                  # Core API logic, models, serializers, and views
│   │   ├── migrations/       # Database migrations
│   │   ├── face_recognition.py # OpenCV & DeepFace face recognition threads
│   │   ├── models.py         # Employee & Attendance schemas
│   │   ├── serializers.py    # DRF Model serializers
│   │   ├── urls.py           # REST endpoints
│   │   └── views.py          # API handlers
│   ├── media/                # Saved profiles and employee photos
│   ├── manage.py             # Django entry point
│   └── db.sqlite3            # SQLite database
│
├── frontend/                 # React.js application
│   ├── public/               # Public assets
│   ├── src/                  # React source code
│   │   ├── App.js            # Main dashboard component
│   │   ├── App.css           # Premium glassmorphic styles and animations
│   │   └── index.js          # React entry point
│   └── package.json          # Node dependencies
│
├── dataset/                  # Temporary and processed image datasets
├── embeddings/               # Local pickle file database for FaceNet embeddings
└── attendance/               # Exported CSV spreadsheets
```

---

## 🛠️ Installation & Setup

### Prerequisite
Make sure you have **Python 3.10+** and **Node.js 18+** installed on your system.

### 1. Backend Installation (Python Virtual Environment)
From the root workspace directory, run:
```bash
# Install all pip requirements
pip install django djangorestframework django-cors-headers deepface opencv-python numpy pandas tf_keras
```

### 2. Frontend Installation (React.js)
Navigate to the `frontend/` directory and install the dependencies:
```bash
cd frontend
npm install axios
```

### 3. Run Database Migrations
Go to the `backend/` directory and initialize the SQLite database:
```bash
cd backend
python manage.py makemigrations api
python manage.py migrate
```

---

## ⚡ Running the System

### Step 1: Start Backend API Server
In a terminal, navigate to the `backend/` folder and run:
```bash
python manage.py runserver
```
The backend API will run on `http://127.0.0.1:8000/`.

### Step 2: Start Frontend Web Portal
In another terminal, navigate to the `frontend/` folder and run:
```bash
npm start
```
The React dashboard will launch at `http://localhost:3000/`.

---

## ⚙️ How the Workflow Works

1. **Register Employee**: Enter the employee's name on the React dashboard.
   - *Option A (Webcam)*: Click **Capture via Webcam**. The backend opens an interactive OpenCV webcam window, grabs 10 frames of the user's face at slightly different angles, processes embeddings, saves a profile picture in database, and closes automatically.
   - *Option B (File Upload)*: Select one or more photos of the employee and click **Upload & Register**.
2. **Generate Embeddings**: FaceNet extracts facial features and saves them as vectors in `embeddings/embeddings.pkl`.
3. **Start Attendance Camera**: Click **Start Scanning** in the dashboard. An OpenCV stream window pops up. It detects faces in real-time, calculates cosine similarities, and labels the frames.
4. **Log Attendance**: Recognized faces (exceeding a `0.55` similarity threshold) are marked `Present` in the SQLite database (throttled to prevent duplicates).
5. **Manage Data**: Delete employees or clear/remove incorrect logs directly from the web portal.
6. **Export Report**: Export today's logs as a CSV file.

---

## 🚀 Production Deployment

### Django Backend
1. **Security Settings**: Set `DEBUG = False` and define `ALLOWED_HOSTS` inside `backend/attendance_system/settings.py`.
2. **CORS Headers**: Restrict `CORS_ALLOW_ALL_ORIGINS = True` to your exact frontend domain by listing it in `CORS_ALLOWED_ORIGINS`.
3. **WSGI Server**: Use **Gunicorn** to run the app in production:
   ```bash
   gunicorn attendance_system.wsgi:application --bind 0.0.0.0:8000
   ```
4. **Nginx Reverse Proxy**: Use Nginx to serve static/media files directly and proxy API requests to Gunicorn on port 8000.

### React Frontend
1. **Build Assets**: Run `npm run build` inside the `frontend/` directory to output optimized production files.
2. **Serve**: Deploy the `build/` folder to a static file host (Netlify, Vercel, Nginx, or AWS S3).
3. **API Endpoint**: Update the `API_BASE_URL` in `App.js` to point to your live backend domain instead of localhost.
