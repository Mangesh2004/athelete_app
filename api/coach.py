"""
AI Coach module for tennis analysis recommendations.
Uses OpenAI GPT to provide personalized coaching feedback.
"""

import os
from typing import Generator
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Model configuration
MODEL = "gpt-5-mini-2025-08-07"


def build_analysis_prompt(metrics: dict) -> str:
    """
    Build the coaching prompt from analysis metrics.
    
    Args:
        metrics: Dictionary containing all motion analysis metrics
        
    Returns:
        Formatted prompt string
    """
    prompt = f"""You are an elite tennis coach and biomechanics analyst with 20+ years of experience coaching professional players.

Based on video analysis of a tennis player's movement, here are the extracted metrics:

## Movement Metrics
- **Cadence/Rhythm:** {metrics.get('cadence', 0):.1f} movements/min
- **Stride Length (Left):** {metrics.get('stride_length_left', 0):.4f}
- **Stride Length (Right):** {metrics.get('stride_length_right', 0):.4f}
- **Ground Contact Time (Left):** {metrics.get('ground_contact_time_left', 0):.3f}s
- **Ground Contact Time (Right):** {metrics.get('ground_contact_time_right', 0):.3f}s

## Body Mechanics
- **Avg Knee Flexion (Left):** {metrics.get('avg_knee_flexion_left', 0):.1f}°
- **Avg Knee Flexion (Right):** {metrics.get('avg_knee_flexion_right', 0):.1f}°
- **Max Knee Flexion (Left):** {metrics.get('max_knee_flexion_left', 0):.1f}°
- **Max Knee Flexion (Right):** {metrics.get('max_knee_flexion_right', 0):.1f}°

## Balance & Symmetry
- **Movement Asymmetry:** {metrics.get('stride_asymmetry_percent', 0):.1f}%
- **Knee Asymmetry:** {metrics.get('knee_asymmetry_percent', 0):.1f}%
- **Vertical Oscillation:** {metrics.get('vertical_oscillation', 0):.4f}

## Motion Events
- Left side events detected: {len(metrics.get('left_foot_strikes', []))}
- Right side events detected: {len(metrics.get('right_foot_strikes', []))}

---

## Your Task

Analyze this tennis player's movement patterns and provide coaching feedback:

1. **Diagnose** the player's movement efficiency and technique
2. **Identify** the single most critical issue affecting their tennis performance
3. **Assign** a Tennis Movement Score from 0-100:
   - 90-100: Elite movement, ATP/WTA level efficiency
   - 75-89: Good movement with minor improvements possible
   - 60-74: Noticeable issues affecting court coverage
   - Below 60: Significant movement problems requiring attention
4. **Recommend** ONE specific tennis drill to improve

---

## Output Format (use this exact structure with markdown):

## � Tennis Movement Analysis

### Diagnosis
[2-3 sentences analyzing the player's movement patterns, footwork, and court positioning based on the data]

### 🎯 Key Issue to Address
[1-2 sentences identifying the most critical problem affecting their tennis game]

### 📊 Tennis Movement Score: X/100
[1 sentence justifying the score]

### 💪 Recommended Drill
**[Tennis Drill Name]**

[2-3 lines explaining how to perform the drill on court and why it helps their specific issue]

### 📈 Expected Improvement
[1 sentence on what to expect with consistent practice, relating to match performance]
"""
    return prompt


def get_coaching_stream(metrics: dict) -> Generator[str, None, None]:
    """
    Stream coaching analysis from OpenAI.
    
    Args:
        metrics: Dictionary containing all motion analysis metrics
        
    Yields:
        Chunks of the response text
    """
    prompt = build_analysis_prompt(metrics)
    
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert tennis coach providing actionable, encouraging feedback on player movement and technique. Be specific and practical with tennis-specific drills."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            stream=True,
            
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
                
    except Exception as e:
        yield f"\n\n❌ Error getting AI analysis: {str(e)}"


def get_coaching_response(metrics: dict) -> str:
    """
    Get complete coaching analysis (non-streaming).
    
    Args:
        metrics: Dictionary containing all motion analysis metrics
        
    Returns:
        Complete response text
    """
    prompt = build_analysis_prompt(metrics)
    
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert tennis coach providing actionable, encouraging feedback on player movement and technique. Be specific and practical with tennis-specific drills."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_completion_tokens=1000,
        temperature=0.7
    )
    
    return response.choices[0].message.content
