"""
Streamlit UI for Athlete Motion Analysis.
Upload tennis videos and view biomechanics analysis.
"""

import streamlit as st
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import tempfile
import os

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Page config
st.set_page_config(
    page_title="GOAT.ai Athlete Analysis",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .metric-value {
        font-size: 2.5em;
        font-weight: bold;
    }
    .metric-label {
        font-size: 0.9em;
        opacity: 0.8;
    }
    .stVideo {
        border-radius: 15px;
        overflow: hidden;
    }
    .analysis-section {
        background: #f8f9fa;
        padding: 20px;
        border-radius: 15px;
        margin: 15px 0;
    }
</style>
""", unsafe_allow_html=True)


def check_api_health():
    """Check if the API is available."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.json()
    except Exception:
        return None


def analyze_video(uploaded_file) -> dict:
    """Send video to API for analysis."""
    files = {"file": (uploaded_file.name, uploaded_file, "video/mp4")}
    response = requests.post(f"{API_URL}/analyze", files=files, timeout=300)
    
    if response.status_code != 200:
        error_detail = response.json().get("detail", "Unknown error")
        raise Exception(error_detail)
    
    return response.json()


def create_knee_angle_chart(result: dict) -> go.Figure:
    """Create knee angle time series chart."""
    fig = make_subplots(rows=1, cols=1)
    
    # Left knee
    if result["knee_angles_left"]:
        fig.add_trace(go.Scatter(
            x=result["knee_timestamps"][:len(result["knee_angles_left"])],
            y=result["knee_angles_left"],
            mode='lines',
            name='Left Knee',
            line=dict(color='#667eea', width=2)
        ))
    
    # Right knee
    if result["knee_angles_right"]:
        fig.add_trace(go.Scatter(
            x=result["knee_timestamps"][:len(result["knee_angles_right"])],
            y=result["knee_angles_right"],
            mode='lines',
            name='Right Knee',
            line=dict(color='#f093fb', width=2)
        ))
    
    fig.update_layout(
        title="Knee Flexion Angle Over Time",
        xaxis_title="Time (seconds)",
        yaxis_title="Angle (degrees)",
        template="plotly_white",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    
    return fig


def create_ankle_trajectory_chart(result: dict) -> go.Figure:
    """Create ankle Y position chart."""
    fig = make_subplots(rows=1, cols=1)
    
    # Left ankle
    if result["ankle_y_left"]:
        fig.add_trace(go.Scatter(
            x=result["ankle_timestamps"][:len(result["ankle_y_left"])],
            y=result["ankle_y_left"],
            mode='lines',
            name='Left Ankle',
            line=dict(color='#667eea', width=2)
        ))
    
    # Right ankle
    if result["ankle_y_right"]:
        fig.add_trace(go.Scatter(
            x=result["ankle_timestamps"][:len(result["ankle_y_right"])],
            y=result["ankle_y_right"],
            mode='lines',
            name='Right Ankle',
            line=dict(color='#f093fb', width=2)
        ))
    
    # Mark foot strikes
    for strike in result.get("left_foot_strikes", []):
        fig.add_vline(x=strike, line_dash="dash", line_color="blue", opacity=0.3)
    
    for strike in result.get("right_foot_strikes", []):
        fig.add_vline(x=strike, line_dash="dash", line_color="magenta", opacity=0.3)
    
    fig.update_layout(
        title="Ankle Vertical Position (Lower = Closer to Ground)",
        xaxis_title="Time (seconds)",
        yaxis_title="Y Position (normalized)",
        template="plotly_white",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        yaxis=dict(autorange="reversed")  # Invert Y so lower appears lower
    )
    
    return fig


def display_metric_card(label: str, value: str, unit: str = ""):
    """Display a styled metric card."""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{value}{unit}</div>
        <div class="metric-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


# Main UI
st.title("GOAT.ai Athlete Analysis")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    # API health check
    health = check_api_health()
    if health:
        st.success("✅ API Connected")
        if health.get("model_loaded"):
            st.success("✅ Model Loaded")
        else:
            st.warning("⚠️ Model not found")
            st.info("""
            Download the model:
            1. Visit [MediaPipe Models](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker#models)
            2. Download `pose_landmarker_heavy.task`
            3. Place in `models/` folder
            """)
    else:
        st.error("❌ API Not Available")
        st.info(f"Start the API server:\n```\ncd api\nuvicorn main:app --reload\n```")
    


# Main content
uploaded_file = st.file_uploader(
    "Upload Tennis Video",
    type=["mp4", "mov", "avi", "mkv", "webm"],
    help="Upload a video of a tennis player (side view recommended)"
)

if uploaded_file:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📹 Original Video")
        st.video(uploaded_file)
    
    # Analyze button
    if st.button("🔬 Analyze Video", type="primary", use_container_width=True):
        with st.spinner("Analyzing video... This may take a minute."):
            try:
                result = analyze_video(uploaded_file)
                st.session_state.analysis_result = result
                st.success("✅ Analysis complete!")
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")
    
    # Display results if available
    if "analysis_result" in st.session_state:
        result = st.session_state.analysis_result
        
        with col2:
            st.subheader("🎬 Annotated Video")
            video_url = f"{API_URL}/annotated-video/{result['video_id']}"
            st.video(video_url)
        
        st.divider()
        
        # Key metrics
        st.subheader("📊 Key Metrics")
        
        m1, m2, m3, m4 = st.columns(4)
        
        with m1:
            st.metric(
                label="Cadence",
                value=f"{result['cadence']:.0f}",
                help="Steps per minute"
            )
        
        with m2:
            avg_knee = (result['avg_knee_flexion_left'] + result['avg_knee_flexion_right']) / 2
            st.metric(
                label="Avg Knee Flexion",
                value=f"{avg_knee:.0f}°",
                help="Average knee angle during movement"
            )
        
        with m3:
            avg_stride = (result['stride_length_left'] + result['stride_length_right']) / 2
            st.metric(
                label="Stride Length",
                value=f"{avg_stride:.3f}",
                help="Normalized stride length"
            )
        
        with m4:
            st.metric(
                label="Asymmetry",
                value=f"{result['stride_asymmetry_percent']:.1f}%",
                help="Left-right stride difference",
                delta=None if result['stride_asymmetry_percent'] < 10 else "High",
                delta_color="inverse"
            )
        
        # Detailed metrics
        st.divider()
        st.subheader("🔍 Detailed Analysis")
        
        tab1, tab2, tab3 = st.tabs(["📈 Charts", "📋 All Metrics", "ℹ️ Video Info"])
        
        with tab1:
            # Knee angle chart
            st.plotly_chart(
                create_knee_angle_chart(result),
                use_container_width=True
            )
            
            # Ankle trajectory chart
            st.plotly_chart(
                create_ankle_trajectory_chart(result),
                use_container_width=True
            )
        
        with tab2:
            col_l, col_r = st.columns(2)
            
            with col_l:
                st.markdown("**Left Side**")
                st.write(f"- Avg Knee Flexion: {result['avg_knee_flexion_left']:.1f}°")
                st.write(f"- Max Knee Flexion: {result['max_knee_flexion_left']:.1f}°")
                st.write(f"- Stride Length: {result['stride_length_left']:.4f}")
                st.write(f"- Ground Contact: {result['ground_contact_time_left']:.3f}s")
                st.write(f"- Foot Strikes: {len(result['left_foot_strikes'])}")
            
            with col_r:
                st.markdown("**Right Side**")
                st.write(f"- Avg Knee Flexion: {result['avg_knee_flexion_right']:.1f}°")
                st.write(f"- Max Knee Flexion: {result['max_knee_flexion_right']:.1f}°")
                st.write(f"- Stride Length: {result['stride_length_right']:.4f}")
                st.write(f"- Ground Contact: {result['ground_contact_time_right']:.3f}s")
                st.write(f"- Foot Strikes: {len(result['right_foot_strikes'])}")
            
            st.divider()
            st.markdown("**Overall**")
            st.write(f"- Cadence: {result['cadence']:.1f} steps/min")
            st.write(f"- Vertical Oscillation: {result['vertical_oscillation']:.4f}")
            st.write(f"- Stride Asymmetry: {result['stride_asymmetry_percent']:.1f}%")
            st.write(f"- Knee Asymmetry: {result['knee_asymmetry_percent']:.1f}%")
        
        with tab3:
            st.write(f"- **Video ID:** {result['video_id']}")
            st.write(f"- **Duration:** {result['duration_seconds']:.2f} seconds")
            st.write(f"- **Frame Rate:** {result['fps']:.1f} FPS")
            st.write(f"- **Total Frames:** {result['total_frames']}")
            st.write(f"- **Frames with Pose:** {result['frames_with_pose']}")
            detection_rate = result['frames_with_pose'] / result['total_frames'] * 100 if result['total_frames'] > 0 else 0
            st.write(f"- **Detection Rate:** {detection_rate:.1f}%")
        
        # AI Coach Section
        st.divider()
        st.subheader("🤖 AI Tennis Coach")
        
        if st.button("Get AI Coaching Recommendations", type="primary", use_container_width=True):
            # Prepare metrics for coach API
            coach_data = {
                "cadence": result['cadence'],
                "stride_length_left": result['stride_length_left'],
                "stride_length_right": result['stride_length_right'],
                "ground_contact_time_left": result['ground_contact_time_left'],
                "ground_contact_time_right": result['ground_contact_time_right'],
                "avg_knee_flexion_left": result['avg_knee_flexion_left'],
                "avg_knee_flexion_right": result['avg_knee_flexion_right'],
                "max_knee_flexion_left": result['max_knee_flexion_left'],
                "max_knee_flexion_right": result['max_knee_flexion_right'],
                "stride_asymmetry_percent": result['stride_asymmetry_percent'],
                "knee_asymmetry_percent": result['knee_asymmetry_percent'],
                "vertical_oscillation": result['vertical_oscillation'],
                "left_foot_strikes": result['left_foot_strikes'],
                "right_foot_strikes": result['right_foot_strikes']
            }
            
            # Stream the response
            with st.spinner("🧠 AI is analyzing your tennis form..."):
                try:
                    import sseclient
                    
                    response = requests.post(
                        f"{API_URL}/coach",
                        json=coach_data,
                        stream=True,
                        headers={"Accept": "text/event-stream"}
                    )
                    
                    if response.status_code == 200:
                        # Create a placeholder for streaming content
                        coach_placeholder = st.empty()
                        full_response = ""
                        
                        client = sseclient.SSEClient(response)
                        for event in client.events():
                            if event.data:
                                full_response += event.data
                                coach_placeholder.markdown(full_response)
                        
                        # Store in session state for persistence
                        st.session_state.coach_response = full_response
                    else:
                        st.error(f"❌ Failed to get coaching: {response.text}")
                        
                except ImportError:
                    # Fallback: non-streaming request
                    st.warning("Installing sseclient for streaming...")
                    response = requests.post(f"{API_URL}/coach", json=coach_data)
                    if response.status_code == 200:
                        # Parse SSE response manually
                        lines = response.text.strip().split('\n')
                        content = ""
                        for line in lines:
                            if line.startswith('data:'):
                                content += line[5:].strip()
                        st.markdown(content)
                    else:
                        st.error(f"❌ Failed to get coaching: {response.text}")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        # Display stored coach response if available
        elif "coach_response" in st.session_state:
            st.markdown(st.session_state.coach_response)

else:
    # Show demo/placeholder when no video
    st.info("👆 Upload a tennis video to get started!")
