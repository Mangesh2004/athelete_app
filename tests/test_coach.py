"""
Tests for AI Coach module.
Tests the coaching prompt generation and OpenAI integration.
"""

import pytest
import os
from unittest.mock import Mock, patch, MagicMock

# Set dummy API key for testing
os.environ["OPENAI_API_KEY"] = "test-key"

from api.coach import build_analysis_prompt, get_coaching_stream, get_coaching_response


# Sample metrics fixture
@pytest.fixture
def sample_metrics():
    """Sample tennis movement metrics for testing."""
    return {
        "cadence": 172.5,
        "stride_length_left": 0.0234,
        "stride_length_right": 0.0221,
        "ground_contact_time_left": 0.245,
        "ground_contact_time_right": 0.251,
        "avg_knee_flexion_left": 145.2,
        "avg_knee_flexion_right": 143.8,
        "max_knee_flexion_left": 98.5,
        "max_knee_flexion_right": 101.2,
        "stride_asymmetry_percent": 5.7,
        "knee_asymmetry_percent": 0.97,
        "vertical_oscillation": 0.0312,
        "left_foot_strikes": [0.58, 1.21, 1.86],
        "right_foot_strikes": [0.89, 1.54, 2.18]
    }


class TestBuildAnalysisPrompt:
    """Tests for prompt building."""
    
    def test_prompt_contains_all_metrics(self, sample_metrics):
        """Verify all metrics are included in the prompt."""
        prompt = build_analysis_prompt(sample_metrics)
        
        # Check cadence
        assert "172.5" in prompt
        
        # Check stride lengths
        assert "0.0234" in prompt
        assert "0.0221" in prompt
        
        # Check ground contact times
        assert "0.245" in prompt
        assert "0.251" in prompt
        
        # Check knee flexion
        assert "145.2" in prompt
        assert "143.8" in prompt
        
        # Check asymmetry
        assert "5.7" in prompt
        
        # Check vertical oscillation
        assert "0.0312" in prompt
    
    def test_prompt_has_required_sections(self, sample_metrics):
        """Verify prompt has all required sections."""
        prompt = build_analysis_prompt(sample_metrics)
        
        assert "Gait Metrics" in prompt
        assert "Knee Mechanics" in prompt
        assert "Symmetry" in prompt
        assert "Your Task" in prompt
        assert "Output Format" in prompt
    
    def test_prompt_requests_specific_output(self, sample_metrics):
        """Verify prompt requests specific output format."""
        prompt = build_analysis_prompt(sample_metrics)
        
        assert "Diagnosis" in prompt
        assert "Key Issue" in prompt
        assert "Tennis Movement Score" in prompt
        assert "Recommended Drill" in prompt


class TestGetCoachingStream:
    """Tests for streaming coaching response."""
    
    @patch('api.coach.client')
    def test_streaming_yields_content(self, mock_client, sample_metrics):
        """Test that streaming returns content chunks."""
        # Mock streaming response
        mock_chunk1 = MagicMock()
        mock_chunk1.choices = [MagicMock()]
        mock_chunk1.choices[0].delta.content = "## Analysis"
        
        mock_chunk2 = MagicMock()
        mock_chunk2.choices = [MagicMock()]
        mock_chunk2.choices[0].delta.content = "\n\nYour tennis movement"
        
        mock_client.chat.completions.create.return_value = iter([mock_chunk1, mock_chunk2])
        
        # Collect streamed content
        chunks = list(get_coaching_stream(sample_metrics))
        
        assert len(chunks) == 2
        assert "## Analysis" in chunks[0]
        assert "Your tennis movement" in chunks[1]
    
    @patch('api.coach.client')
    def test_streaming_handles_empty_content(self, mock_client, sample_metrics):
        """Test that streaming handles empty content chunks."""
        mock_chunk = MagicMock()
        mock_chunk.choices = [MagicMock()]
        mock_chunk.choices[0].delta.content = None
        
        mock_client.chat.completions.create.return_value = iter([mock_chunk])
        
        chunks = list(get_coaching_stream(sample_metrics))
        assert len(chunks) == 0
    
    @patch('api.coach.client')
    def test_streaming_handles_error(self, mock_client, sample_metrics):
        """Test that streaming handles API errors gracefully."""
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        
        chunks = list(get_coaching_stream(sample_metrics))
        
        assert len(chunks) == 1
        assert "Error" in chunks[0]


class TestGetCoachingResponse:
    """Tests for non-streaming coaching response."""
    
    @patch('api.coach.client')
    def test_returns_complete_response(self, mock_client, sample_metrics):
        """Test that non-streaming returns complete response."""
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "## Tennis Movement Analysis\n\nYour form looks good!"
        
        mock_client.chat.completions.create.return_value = mock_response
        
        result = get_coaching_response(sample_metrics)
        
        assert "Tennis Movement Analysis" in result
        assert "Your form looks good" in result
    
    @patch('api.coach.client')
    def test_uses_correct_model(self, mock_client, sample_metrics):
        """Test that the correct model is used."""
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Test response"
        
        mock_client.chat.completions.create.return_value = mock_response
        
        get_coaching_response(sample_metrics)
        
        # Verify model parameter
        call_kwargs = mock_client.chat.completions.create.call_args
        assert call_kwargs.kwargs['model'] == 'gpt-5-mini-2025-08-07'


class TestIntegration:
    """Integration tests (require real API key)."""
    
    @pytest.mark.skipif(
        os.getenv("OPENAI_API_KEY", "test-key") == "test-key",
        reason="Requires real OpenAI API key"
    )
    def test_real_api_call(self, sample_metrics):
        """Test actual API call with real key."""
        chunks = list(get_coaching_stream(sample_metrics))
        
        full_response = "".join(chunks)
        
        # Verify response has expected structure
        assert "Tennis Movement" in full_response or "Diagnosis" in full_response
        assert len(full_response) > 100  # Should have substantial content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
