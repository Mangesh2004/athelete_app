"""
Quick test script to see actual AI coach response for tennis analysis.
Run from project root: python tests/test_live_coach.py
"""

import sys
import os

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from api.coach import get_coaching_stream, get_coaching_response

# Sample metrics (realistic tennis movement data)
sample_metrics = {
    "cadence": 168.0,
    "stride_length_left": 0.0245,
    "stride_length_right": 0.0218,
    "ground_contact_time_left": 0.255,
    "ground_contact_time_right": 0.268,
    "avg_knee_flexion_left": 148.5,
    "avg_knee_flexion_right": 142.3,
    "max_knee_flexion_left": 95.2,
    "max_knee_flexion_right": 102.8,
    "stride_asymmetry_percent": 11.7,
    "knee_asymmetry_percent": 4.2,
    "vertical_oscillation": 0.0425,
    "left_foot_strikes": [0.58, 1.21, 1.86, 2.51],
    "right_foot_strikes": [0.89, 1.54, 2.18, 2.82]
}

print("=" * 60)
print("🎾 GOAT.ai - Testing AI Tennis Coach Response")
print("=" * 60)
print("\n📊 Input Metrics:")
print(f"  Movement Rhythm: {sample_metrics['cadence']} movements/min")
print(f"  Movement Asymmetry: {sample_metrics['stride_asymmetry_percent']}%")
print(f"  Knee Asymmetry: {sample_metrics['knee_asymmetry_percent']}%")
print(f"  Vertical Oscillation: {sample_metrics['vertical_oscillation']}")
print("\n" + "=" * 60)
print("🤖 Streaming AI Response:")
print("=" * 60 + "\n")

# Stream the response
full_response = ""
for chunk in get_coaching_stream(sample_metrics):
    print(chunk, end="", flush=True)
    full_response += chunk

print("\n\n" + "=" * 60)
print("✅ Test Complete!")
print(f"Response length: {len(full_response)} characters")
print("=" * 60)
