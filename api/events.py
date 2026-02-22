"""
Gait event detection module.
Detects foot strikes, toe-off events, and calculates cadence/stride metrics.
"""

import numpy as np
from dataclasses import dataclass
from scipy import signal


@dataclass
class GaitEvents:
    """Detected gait events from video analysis."""
    left_foot_strikes: list[float]  # timestamps in seconds
    right_foot_strikes: list[float]
    left_toe_offs: list[float]
    right_toe_offs: list[float]
    cadence: float  # steps per minute
    stride_length_left: float  # normalized units
    stride_length_right: float  # normalized units
    ground_contact_time_left: float  # seconds
    ground_contact_time_right: float  # seconds


def smooth_signal(data: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Apply moving average smoothing to reduce noise.
    
    Args:
        data: Input signal
        window_size: Size of smoothing window
        
    Returns:
        Smoothed signal
    """
    if len(data) < window_size:
        return data
    
    kernel = np.ones(window_size) / window_size
    return np.convolve(data, kernel, mode='same')


def detect_foot_strikes(
    ankle_y: np.ndarray,
    timestamps: np.ndarray,
    fps: float
) -> list[float]:
    """
    Detect foot strike events from ankle vertical position.
    
    Foot strike occurs when the ankle stops moving downward
    (velocity changes from negative to positive in image coordinates,
    where Y increases downward).
    
    Args:
        ankle_y: Array of ankle Y positions (normalized 0-1)
        timestamps: Array of timestamps in seconds
        fps: Frames per second
        
    Returns:
        List of foot strike times in seconds
    """
    if len(ankle_y) < 3:
        return []
    
    # Smooth the signal to reduce noise
    smoothed = smooth_signal(ankle_y, window_size=5)
    
    # Calculate velocity
    velocity = np.diff(smoothed) * fps
    
    # Find zero crossings (negative to positive = foot strike in image coords)
    # In normalized coords, larger Y = lower in image = closer to ground
    foot_strikes = []
    
    for i in range(1, len(velocity)):
        # Foot strike: velocity goes from positive (moving down) to negative (moving up)
        if velocity[i-1] > 0 and velocity[i] <= 0:
            # Use the timestamp at the crossing point
            if i < len(timestamps):
                foot_strikes.append(timestamps[i])
    
    return foot_strikes


def detect_toe_offs(
    ankle_y: np.ndarray,
    timestamps: np.ndarray,
    fps: float
) -> list[float]:
    """
    Detect toe-off events from ankle vertical position.
    
    Toe-off occurs when the ankle starts moving upward rapidly.
    
    Args:
        ankle_y: Array of ankle Y positions
        timestamps: Array of timestamps
        fps: Frames per second
        
    Returns:
        List of toe-off times in seconds
    """
    if len(ankle_y) < 3:
        return []
    
    smoothed = smooth_signal(ankle_y, window_size=5)
    velocity = np.diff(smoothed) * fps
    
    toe_offs = []
    
    for i in range(1, len(velocity)):
        # Toe-off: velocity goes from small/negative to large negative (rapid upward)
        if velocity[i-1] >= 0 and velocity[i] < 0:
            if i < len(timestamps):
                toe_offs.append(timestamps[i])
    
    return toe_offs


def calculate_cadence(foot_strikes: list[float], duration: float) -> float:
    """
    Calculate movement cadence in steps per minute.
    
    Args:
        foot_strikes: List of all foot strike times (both feet)
        duration: Total video duration in seconds
        
    Returns:
        Cadence in steps per minute
    """
    if duration <= 0 or len(foot_strikes) < 2:
        return 0.0
    
    # Method 1: Total steps / duration
    cadence = len(foot_strikes) / duration * 60
    
    return round(cadence, 1)


def calculate_stride_length(
    hip_x: np.ndarray,
    timestamps: np.ndarray,
    foot_strikes: list[float]
) -> float:
    """
    Estimate stride length from hip horizontal displacement between foot strikes.
    
    Args:
        hip_x: Array of hip X positions
        timestamps: Array of timestamps
        foot_strikes: List of foot strike times
        
    Returns:
        Average stride length in normalized units
    """
    if len(foot_strikes) < 2 or len(hip_x) < 2:
        return 0.0
    
    stride_lengths = []
    
    for i in range(len(foot_strikes) - 1):
        t1 = foot_strikes[i]
        t2 = foot_strikes[i + 1]
        
        # Find indices for these timestamps
        idx1 = np.argmin(np.abs(timestamps - t1))
        idx2 = np.argmin(np.abs(timestamps - t2))
        
        if idx1 < len(hip_x) and idx2 < len(hip_x):
            stride = abs(hip_x[idx2] - hip_x[idx1])
            stride_lengths.append(stride)
    
    if not stride_lengths:
        return 0.0
    
    return round(np.mean(stride_lengths), 4)


def calculate_ground_contact_time(
    foot_strikes: list[float],
    toe_offs: list[float]
) -> float:
    """
    Calculate average ground contact time.
    
    Args:
        foot_strikes: List of foot strike times
        toe_offs: List of toe-off times
        
    Returns:
        Average ground contact time in seconds
    """
    if not foot_strikes or not toe_offs:
        return 0.0
    
    contact_times = []
    
    for strike in foot_strikes:
        # Find the next toe-off after this strike
        next_toe_offs = [t for t in toe_offs if t > strike]
        if next_toe_offs:
            contact_time = next_toe_offs[0] - strike
            # Sanity check: contact time should be between 0.1 and 0.5 seconds
            if 0.05 <= contact_time <= 0.5:
                contact_times.append(contact_time)
    
    if not contact_times:
        return 0.0
    
    return round(np.mean(contact_times), 3)


def analyze_gait_events(frames_data: list, fps: float) -> GaitEvents:
    """
    Perform complete gait event analysis.
    
    Args:
        frames_data: List of FrameData objects
        fps: Video frame rate
        
    Returns:
        GaitEvents object with all detected events and metrics
    """
    from .metrics import extract_joint_trajectory
    
    # Extract ankle trajectories
    timestamps_left, ankle_y_left = extract_joint_trajectory(
        frames_data, 'left_ankle', 'y'
    )
    timestamps_right, ankle_y_right = extract_joint_trajectory(
        frames_data, 'right_ankle', 'y'
    )
    
    # Extract hip trajectories for stride length
    _, hip_x_left = extract_joint_trajectory(frames_data, 'left_hip', 'x')
    _, hip_x_right = extract_joint_trajectory(frames_data, 'right_hip', 'x')
    
    # Detect foot strikes
    left_strikes = detect_foot_strikes(ankle_y_left, timestamps_left, fps)
    right_strikes = detect_foot_strikes(ankle_y_right, timestamps_right, fps)
    
    # Detect toe-offs
    left_toe_offs = detect_toe_offs(ankle_y_left, timestamps_left, fps)
    right_toe_offs = detect_toe_offs(ankle_y_right, timestamps_right, fps)
    
    # Calculate duration
    all_timestamps = np.concatenate([timestamps_left, timestamps_right]) if len(timestamps_left) > 0 or len(timestamps_right) > 0 else np.array([0])
    duration = np.max(all_timestamps) - np.min(all_timestamps) if len(all_timestamps) > 0 else 0
    
    # Calculate metrics
    all_strikes = sorted(left_strikes + right_strikes)
    cadence = calculate_cadence(all_strikes, duration)
    
    stride_left = calculate_stride_length(hip_x_left, timestamps_left, left_strikes)
    stride_right = calculate_stride_length(hip_x_right, timestamps_right, right_strikes)
    
    gct_left = calculate_ground_contact_time(left_strikes, left_toe_offs)
    gct_right = calculate_ground_contact_time(right_strikes, right_toe_offs)
    
    return GaitEvents(
        left_foot_strikes=left_strikes,
        right_foot_strikes=right_strikes,
        left_toe_offs=left_toe_offs,
        right_toe_offs=right_toe_offs,
        cadence=cadence,
        stride_length_left=stride_left,
        stride_length_right=stride_right,
        ground_contact_time_left=gct_left,
        ground_contact_time_right=gct_right
    )
