"""
Pose extraction module using MediaPipe Pose Landmarker.
Processes video frames and extracts 33 body landmarks per frame.
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from dataclasses import dataclass
from typing import Optional
import os


@dataclass
class LandmarkData:
    """Single landmark with coordinates and visibility."""
    x: float
    y: float
    z: float
    visibility: float


@dataclass
class FrameData:
    """Pose data for a single frame."""
    frame_id: int
    timestamp_ms: int
    landmarks: dict[str, LandmarkData]
    world_landmarks: dict[str, LandmarkData]


# MediaPipe landmark indices for tennis movement analysis
LANDMARK_NAMES = {
    0: "nose",
    11: "left_shoulder",
    12: "right_shoulder",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

# Connections for skeleton drawing
POSE_CONNECTIONS = [
    (11, 12),  # shoulders
    (11, 23),  # left torso
    (12, 24),  # right torso
    (23, 24),  # hips
    (23, 25),  # left thigh
    (24, 26),  # right thigh
    (25, 27),  # left shin
    (26, 28),  # right shin
    (27, 29),  # left ankle-heel
    (28, 30),  # right ankle-heel
    (27, 31),  # left ankle-toe
    (28, 32),  # right ankle-toe
]


class PoseExtractor:
    """Extracts pose landmarks from video using MediaPipe."""
    
    def __init__(self, model_path: str):
        """
        Initialize the pose extractor.
        
        Args:
            model_path: Path to the MediaPipe pose landmarker .task file
        """
        self.model_path = model_path
        self._validate_model()
    
    def _validate_model(self):
        """Check if model file exists."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}. "
                "Download from: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker#models"
            )
    
    def process_video(self, video_path: str) -> tuple[list[FrameData], float, int, int]:
        """
        Process a video and extract pose landmarks for each frame.
        
        Args:
            video_path: Path to the input video file
            
        Returns:
            Tuple of (frames_data, fps, width, height)
        """
        # Create pose landmarker options for VIDEO mode
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        
        frames_data = []
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            frame_id = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Create MediaPipe Image
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                # Calculate timestamp in milliseconds
                timestamp_ms = int(frame_id * 1000 / fps)
                
                # Detect pose
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                
                # Extract landmarks if pose detected
                if result.pose_landmarks and len(result.pose_landmarks) > 0:
                    landmarks = self._extract_landmarks(result.pose_landmarks[0])
                    world_landmarks = {}
                    
                    if result.pose_world_landmarks and len(result.pose_world_landmarks) > 0:
                        world_landmarks = self._extract_landmarks(result.pose_world_landmarks[0])
                    
                    frames_data.append(FrameData(
                        frame_id=frame_id,
                        timestamp_ms=timestamp_ms,
                        landmarks=landmarks,
                        world_landmarks=world_landmarks
                    ))
                
                frame_id += 1
        
        cap.release()
        return frames_data, fps, width, height
    
    def _extract_landmarks(self, landmarks) -> dict[str, LandmarkData]:
        """Extract relevant landmarks into a dictionary."""
        result = {}
        for idx, name in LANDMARK_NAMES.items():
            lm = landmarks[idx]
            result[name] = LandmarkData(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=lm.visibility if hasattr(lm, 'visibility') else 1.0
            )
        return result
    
    def create_annotated_video(
        self,
        video_path: str,
        frames_data: list[FrameData],
        output_path: str,
        fps: float,
        width: int,
        height: int
    ) -> str:
        """
        Create a video with skeleton overlay.
        
        Args:
            video_path: Path to original video
            frames_data: Extracted pose data
            output_path: Path for output video
            fps: Video frame rate
            width: Video width
            height: Video height
            
        Returns:
            Path to the annotated video
        """
        # Create frame lookup
        frame_lookup = {fd.frame_id: fd for fd in frames_data}
        
        # Open input video
        cap = cv2.VideoCapture(video_path)
        
        # Create video writer with H.264 codec for browser compatibility
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_id in frame_lookup:
                frame = self._draw_skeleton(frame, frame_lookup[frame_id], width, height)
            
            out.write(frame)
            frame_id += 1
        
        cap.release()
        out.release()
        
        return output_path
    
    def _draw_skeleton(
        self,
        frame: np.ndarray,
        frame_data: FrameData,
        width: int,
        height: int
    ) -> np.ndarray:
        """Draw skeleton overlay on a frame."""
        landmarks = frame_data.landmarks
        
        # Draw connections
        for start_idx, end_idx in POSE_CONNECTIONS:
            start_name = LANDMARK_NAMES.get(start_idx)
            end_name = LANDMARK_NAMES.get(end_idx)
            
            if start_name in landmarks and end_name in landmarks:
                start_lm = landmarks[start_name]
                end_lm = landmarks[end_name]
                
                # Skip if low visibility
                if start_lm.visibility < 0.5 or end_lm.visibility < 0.5:
                    continue
                
                start_point = (int(start_lm.x * width), int(start_lm.y * height))
                end_point = (int(end_lm.x * width), int(end_lm.y * height))
                
                cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
        
        # Draw landmarks
        for name, lm in landmarks.items():
            if lm.visibility < 0.5:
                continue
            
            point = (int(lm.x * width), int(lm.y * height))
            cv2.circle(frame, point, 5, (0, 0, 255), -1)
        
        return frame
