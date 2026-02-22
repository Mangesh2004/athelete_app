# 🏃 Athlete Motion Analysis MVP

AI-powered tennis biomechanics analysis using MediaPipe Pose Landmarker.

## Features

- **Video Upload** - Analyze tennis videos (side view recommended)
- **Pose Detection** - Extract 33 body landmarks per frame
- **Gait Metrics** - Cadence, stride length, ground contact time
- **Knee Analysis** - Flexion angles over time
- **Symmetry Score** - Left-right asymmetry detection
- **Annotated Video** - Skeleton overlay visualization

## Setup

### 1. Create Conda Environment

```bash
conda create -n athlete python=3.11
conda activate athlete
pip install -r requirements.txt
```

### 2. Download MediaPipe Model

1. Visit [MediaPipe Pose Landmarker Models](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker#models)
2. Download `pose_landmarker_heavy.task` (best accuracy)
3. Place in `models/` folder

### 3. Run the Application

**Terminal 1 - Start API:**
```bash
cd d:\athelete_app
python -m uvicorn api.main:app --reload --port 8000
```

**Terminal 2 - Start UI:**
```bash
cd d:\athelete_app
streamlit run ui/app.py
```

### 4. Open in Browser

- **UI**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs

## Project Structure

```
athelete_app/
├── api/
│   ├── main.py       # FastAPI endpoints
│   ├── pose.py       # MediaPipe pose extraction
│   ├── metrics.py    # Biomechanics calculations
│   └── events.py     # Gait event detection
├── ui/
│   └── app.py        # Streamlit frontend
├── data/uploads/     # Temporary video storage
├── models/           # MediaPipe model files
└── requirements.txt
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/analyze` | POST | Upload video, get analysis |
| `/annotated-video/{id}` | GET | Download skeleton video |
| `/health` | GET | Check API status |

## Tips for Best Results

- 📹 Use **side view** footage
- 🏃 Keep **full body** in frame
- 💡 Ensure **good lighting**
- ⏱️ **5-10 second** clips work best
