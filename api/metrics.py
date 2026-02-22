"""
Biomechanics metrics calculation module.
Computes angles, velocities, and symmetry from pose landmarks.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class MovementMetrics:
    """Aggregated tennis movement biomechanics metrics."""
    cadence: float  # steps per minute
    avg_knee_flexion_left: float  # degrees
    avg_knee_flexion_right: float  # degrees
    max_knee_flexion_left: float  # degrees
    max_knee_flexion_right: float  # degrees
    stride_length_left: float  # normalized units
    stride_length_right: float  # normalized units
    asymmetry_percent: float  # percentage
    ground_contact_time_avg: float  # seconds
    vertical_oscillation: float  # normalized units


def calculate_angle(a: tuple, b: tuple, c: tuple) -> float:
    """
    Calculate the angle at point b formed by points a-b-c.
    
    Args:
        a: First point (x, y)
        b: Vertex point (x, y)
        c: Third point (x, y)
        
    Returns:
        Angle in degrees (0-180)
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ba = a - b
    bc = c - b
    
    # Handle zero-length vectors
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    
    if norm_ba == 0 or norm_bc == 0:
        return 0.0
    
    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    # Clamp to avoid numerical errors with arccos
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine_angle))
    
    return angle


def calculate_knee_flexion(
    hip: tuple,
    knee: tuple,
    ankle: tuple
) -> float:
    """
    Calculate knee flexion angle.
    
    Args:
        hip: Hip landmark (x, y)
        knee: Knee landmark (x, y)
        ankle: Ankle landmark (x, y)
        
    Returns:
        Knee angle in degrees (180 = fully extended, <90 = deep flexion)
    """
    return calculate_angle(hip, knee, ankle)


def calculate_velocity(positions: np.ndarray, fps: float) -> np.ndarray:
    """
    Calculate velocity from position time series.
    
    Args:
        positions: Array of positions over time
        fps: Frames per second
        
    Returns:
        Array of velocities (one less than input length)
    """
    if len(positions) < 2:
        return np.array([])
    
    return np.diff(positions) * fps


def calculate_symmetry_score(left_values: list, right_values: list) -> float:
    """
    Calculate left-right asymmetry as a percentage.
    
    Args:
        left_values: List of left-side measurements
        right_values: List of right-side measurements
        
    Returns:
        Asymmetry percentage (0 = perfectly symmetric)
    """
    if not left_values or not right_values:
        return 0.0
    
    left_mean = np.mean(left_values)
    right_mean = np.mean(right_values)
    
    if left_mean + right_mean == 0:
        return 0.0
    
    asymmetry = abs(left_mean - right_mean) / ((left_mean + right_mean) / 2) * 100
    return round(asymmetry, 2)


def extract_joint_trajectory(
    frames_data: list,
    joint_name: str,
    coordinate: str = 'y'
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract the trajectory of a joint over time.
    
    Args:
        frames_data: List of FrameData objects
        joint_name: Name of the joint (e.g., 'left_ankle')
        coordinate: Which coordinate to extract ('x', 'y', or 'z')
        
    Returns:
        Tuple of (timestamps, positions)
    """
    timestamps = []
    positions = []
    
    for fd in frames_data:
        if joint_name in fd.landmarks:
            lm = fd.landmarks[joint_name]
            timestamps.append(fd.timestamp_ms / 1000.0)  # Convert to seconds
            positions.append(getattr(lm, coordinate))
    
    return np.array(timestamps), np.array(positions)


def calculate_knee_angles_over_time(
    frames_data: list,
    side: str = 'left'
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate knee flexion angles for each frame.
    
    Args:
        frames_data: List of FrameData objects
        side: 'left' or 'right'
        
    Returns:
        Tuple of (timestamps, angles)
    """
    hip_name = f"{side}_hip"
    knee_name = f"{side}_knee"
    ankle_name = f"{side}_ankle"
    
    timestamps = []
    angles = []
    
    for fd in frames_data:
        if all(name in fd.landmarks for name in [hip_name, knee_name, ankle_name]):
            hip = fd.landmarks[hip_name]
            knee = fd.landmarks[knee_name]
            ankle = fd.landmarks[ankle_name]
            
            # Check visibility
            if hip.visibility < 0.5 or knee.visibility < 0.5 or ankle.visibility < 0.5:
                continue
            
            angle = calculate_knee_flexion(
                (hip.x, hip.y),
                (knee.x, knee.y),
                (ankle.x, ankle.y)
            )
            
            timestamps.append(fd.timestamp_ms / 1000.0)
            angles.append(angle)
    
    return np.array(timestamps), np.array(angles)


def calculate_vertical_oscillation(frames_data: list) -> float:
    """
    Calculate average vertical oscillation of the hip.
    
    Args:
        frames_data: List of FrameData objects
        
    Returns:
        Vertical oscillation in normalized units
    """
    _, left_hip_y = extract_joint_trajectory(frames_data, 'left_hip', 'y')
    _, right_hip_y = extract_joint_trajectory(frames_data, 'right_hip', 'y')
    
    if len(left_hip_y) == 0 or len(right_hip_y) == 0:
        return 0.0
    
    # Average both hips
    hip_y = (left_hip_y[:min(len(left_hip_y), len(right_hip_y))] + 
             right_hip_y[:min(len(left_hip_y), len(right_hip_y))]) / 2
    
    if len(hip_y) < 2:
        return 0.0
    
    # Calculate peak-to-peak oscillation
    oscillation = np.max(hip_y) - np.min(hip_y)
    return round(oscillation, 4)
