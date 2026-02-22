"""
FastAPI backend for athlete motion analysis.
Provides endpoints for video upload, analysis, and annotated video retrieval.
"""

import os
import uuid
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .pose import PoseExtractor, FrameData
from .metrics import (
    calculate_knee_angles_over_time,
    calculate_symmetry_score,
    calculate_vertical_oscillation,
    extract_joint_trajectory
)
from .events import analyze_gait_events
from .coach import get_coaching_stream


# Configuration
UPLOAD_DIR = Path(__file__).parent.parent / "data" / "uploads"
MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_PATH = MODEL_DIR / "pose_landmarker_heavy.task"

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Response models
class AnalysisResult(BaseModel):
    """Complete analysis result."""
    video_id: str
    duration_seconds: float
    fps: float
    total_frames: int
    frames_with_pose: int
    
    # Gait metrics
    cadence: float
    stride_length_left: float
    stride_length_right: float
    ground_contact_time_left: float
    ground_contact_time_right: float
    
    # Knee metrics
    avg_knee_flexion_left: float
    avg_knee_flexion_right: float
    max_knee_flexion_left: float
    max_knee_flexion_right: float
    
    # Symmetry
    stride_asymmetry_percent: float
    knee_asymmetry_percent: float
    
    # Vertical oscillation
    vertical_oscillation: float
    
    # Time series data (for charts)
    knee_angles_left: list[float]
    knee_angles_right: list[float]
    knee_timestamps: list[float]
    ankle_y_left: list[float]
    ankle_y_right: list[float]
    ankle_timestamps: list[float]
    
    # Events
    left_foot_strikes: list[float]
    right_foot_strikes: list[float]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool


# Create FastAPI app
app = FastAPI(
    title="Athlete Motion Analysis API",
    description="Analyze tennis videos using MediaPipe pose detection",
    version="1.0.0"
)

# Add CORS middleware for Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def cleanup_file(path: str):
    """Background task to clean up uploaded files."""
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and model availability."""
    model_exists = MODEL_PATH.exists()
    return HealthResponse(
        status="healthy",
        model_loaded=model_exists
    )


@app.post("/analyze", response_model=AnalysisResult)
async def analyze_video(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Analyze a tennis video and return biomechanics metrics.
    
    Args:
        file: Video file (mp4, mov, avi)
        
    Returns:
        Complete analysis results including metrics and time-series data
    """
    # Validate file type
    allowed_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {allowed_extensions}"
        )
    
    # Check model exists
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Model file not found at {MODEL_PATH}. "
                   "Download from: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker#models"
        )
    
    # Generate unique ID and save file
    video_id = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{video_id}{file_ext}"
    
    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")
    
    try:
        # Initialize pose extractor
        extractor = PoseExtractor(str(MODEL_PATH))
        
        # Process video
        frames_data, fps, width, height = extractor.process_video(str(video_path))
        
        if not frames_data:
            raise HTTPException(
                status_code=422,
                detail="No poses detected in video. Ensure the athlete is visible."
            )
        
        # Calculate duration
        duration = frames_data[-1].timestamp_ms / 1000.0 if frames_data else 0
        
        # Analyze gait events
        gait_events = analyze_gait_events(frames_data, fps)
        
        # Calculate knee angles
        knee_ts_left, knee_angles_left = calculate_knee_angles_over_time(frames_data, 'left')
        knee_ts_right, knee_angles_right = calculate_knee_angles_over_time(frames_data, 'right')
        
        # Extract ankle trajectories
        ankle_ts_left, ankle_y_left = extract_joint_trajectory(frames_data, 'left_ankle', 'y')
        ankle_ts_right, ankle_y_right = extract_joint_trajectory(frames_data, 'right_ankle', 'y')
        
        # Calculate symmetry
        stride_asymmetry = calculate_symmetry_score(
            [gait_events.stride_length_left],
            [gait_events.stride_length_right]
        )
        
        knee_asymmetry = calculate_symmetry_score(
            list(knee_angles_left) if len(knee_angles_left) > 0 else [0],
            list(knee_angles_right) if len(knee_angles_right) > 0 else [0]
        )
        
        # Vertical oscillation
        vert_osc = calculate_vertical_oscillation(frames_data)
        
        # Create annotated video
        annotated_path = UPLOAD_DIR / f"{video_id}_annotated.mp4"
        extractor.create_annotated_video(
            str(video_path),
            frames_data,
            str(annotated_path),
            fps, width, height
        )
        
        # Use common timestamps for charts
        common_knee_ts = knee_ts_left.tolist() if len(knee_ts_left) >= len(knee_ts_right) else knee_ts_right.tolist()
        common_ankle_ts = ankle_ts_left.tolist() if len(ankle_ts_left) >= len(ankle_ts_right) else ankle_ts_right.tolist()
        
        return AnalysisResult(
            video_id=video_id,
            duration_seconds=round(duration, 2),
            fps=round(fps, 1),
            total_frames=frames_data[-1].frame_id + 1 if frames_data else 0,
            frames_with_pose=len(frames_data),
            
            cadence=gait_events.cadence,
            stride_length_left=gait_events.stride_length_left,
            stride_length_right=gait_events.stride_length_right,
            ground_contact_time_left=gait_events.ground_contact_time_left,
            ground_contact_time_right=gait_events.ground_contact_time_right,
            
            avg_knee_flexion_left=round(float(knee_angles_left.mean()), 1) if len(knee_angles_left) > 0 else 0,
            avg_knee_flexion_right=round(float(knee_angles_right.mean()), 1) if len(knee_angles_right) > 0 else 0,
            max_knee_flexion_left=round(float(knee_angles_left.min()), 1) if len(knee_angles_left) > 0 else 0,
            max_knee_flexion_right=round(float(knee_angles_right.min()), 1) if len(knee_angles_right) > 0 else 0,
            
            stride_asymmetry_percent=stride_asymmetry,
            knee_asymmetry_percent=knee_asymmetry,
            vertical_oscillation=vert_osc,
            
            knee_angles_left=knee_angles_left.tolist(),
            knee_angles_right=knee_angles_right.tolist(),
            knee_timestamps=common_knee_ts,
            ankle_y_left=ankle_y_left.tolist(),
            ankle_y_right=ankle_y_right.tolist(),
            ankle_timestamps=common_ankle_ts,
            
            left_foot_strikes=gait_events.left_foot_strikes,
            right_foot_strikes=gait_events.right_foot_strikes
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/annotated-video/{video_id}")
async def get_annotated_video(video_id: str):
    """
    Retrieve the annotated video with skeleton overlay.
    
    Args:
        video_id: The video ID returned from /analyze
        
    Returns:
        Video file with skeleton overlay
    """
    video_path = UPLOAD_DIR / f"{video_id}_annotated.mp4"
    
    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Annotated video not found for ID: {video_id}"
        )
    
    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=f"analysis_{video_id}.mp4"
    )


@app.delete("/video/{video_id}")
async def delete_video(video_id: str):
    """
    Delete uploaded and annotated videos to free up space.
    
    Args:
        video_id: The video ID to delete
    """
    deleted = []
    
    # Find and delete all files with this video_id
    for file in UPLOAD_DIR.glob(f"{video_id}*"):
        try:
            file.unlink()
            deleted.append(file.name)
        except Exception:
            pass
    
    return {"deleted": deleted}


class CoachRequest(BaseModel):
    """Request model for AI coaching."""
    cadence: float
    stride_length_left: float
    stride_length_right: float
    ground_contact_time_left: float
    ground_contact_time_right: float
    avg_knee_flexion_left: float
    avg_knee_flexion_right: float
    max_knee_flexion_left: float
    max_knee_flexion_right: float
    stride_asymmetry_percent: float
    knee_asymmetry_percent: float
    vertical_oscillation: float
    left_foot_strikes: list[float]
    right_foot_strikes: list[float]


@app.post("/coach")
async def get_ai_coaching(request: CoachRequest):
    """
    Get AI-powered coaching recommendations based on analysis metrics.
    
    Returns a streaming response with coaching advice.
    """
    metrics = request.model_dump()
    
    async def generate():
        for chunk in get_coaching_stream(metrics):
            yield {"data": chunk}
    
    return EventSourceResponse(generate())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
