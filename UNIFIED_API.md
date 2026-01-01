# Unified Gemini API - Quick Reference

## Overview
The system now uses a **SINGLE comprehensive API request** to Gemini that handles:
- Multi-media upload (video, audio, images)
- Detailed analysis of each media file
- Professional editing plan generation
- Custom VFX code for missing tools
- All in one efficient API call

## Key Features

### 1. Multi-Media Support
```python
media_paths = [
    "video.mp4",      # Video file
    "audio.mp3",      # Background music
    "logo.png"        # Overlay image
]

agent.process_request(
    user_prompt="Add background music and logo",
    media_paths=media_paths
)
```

### 2. Comprehensive Single Request
The `GeminiClient.comprehensive_media_analysis()` method returns:

```json
{
  "analysis": {
    "media_files": [
      {
        "filename": "video.mp4",
        "type": "video",
        "content": "Detailed description...",
        "duration_seconds": 30.5,
        "key_moments": [...],
        "mood": "energetic",
        "quality_score": 0.85
      }
    ]
  },
  
  "editing_plan": {
    "objective": "Add music and logo overlay",
    "operations": [
      {
        "step": 1,
        "tool": "add_audio",
        "parameters": {...},
        "estimated_time_seconds": 5.0
      }
    ]
  },
  
  "custom_code": {
    "needed": true,
    "functions": [
      {
        "name": "apply_logo_overlay",
        "code": "def apply_logo_overlay(video, logo, position='top-right'):\n...",
        "usage_example": "..."
      }
    ]
  },
  
  "recommendations": {
    "improvements": [...],
    "alternatives": [...]
  }
}
```

### 3. Media Validation
Automatic validation before upload:
- ✅ File existence and readability
- ✅ Format support check
- ✅ File size limits (2GB max)
- ✅ Type detection (video/audio/image)

### 4. Supported Formats

**Videos**: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.flv`
**Audio**: `.mp3`, `.wav`, `.aac`, `.m4a`, `.flac`, `.ogg`
**Images**: `.jpg`, `.png`, `.gif`, `.webp`, `.bmp`, `.tiff`

## Usage Examples

### Single Video Edit
```python
result = agent.process_request(
    user_prompt="Make it cinematic with slow motion",
    media_paths="my_video.mp4"
)
```

### Multi-Media Composition
```python
result = agent.process_request(
    user_prompt="Create a montage with these clips and add epic music",
    media_paths=[
        "clip1.mp4",
        "clip2.mp4",
        "clip3.mp4",
        "epic_music.mp3"
    ]
)
```

### Audio-Only Processing
```python
result = agent.process_request(
    user_prompt="Remove background noise and normalize volume",
    media_paths="podcast.wav"
)
```

## Response Structure

### Successful Response
```python
{
    "success": True,
    "plan": {
        "source": "gemini",
        "analysis": {...},
        "operations": [...],
        "custom_code": {...},
        "complexity": "medium",
        "confidence": 0.9
    },
    "message": "Edit completed successfully",
    "operations_completed": ["add_audio", "apply_effect"]
}
```

### Error Response
```python
{
    "success": False,
    "error": "Description of error",
    "message": "Failed to process request"
}
```

## Agent Learning Flow

1. **First Request**: Agent consults Gemini (low confidence)
2. **Memory Storage**: Successful edit saved with plan
3. **Similar Request**: Agent finds memory (high similarity > 0.85)
4. **Local Handling**: Agent handles locally without Gemini
5. **Confidence Growth**: Agent learns over time

## Token Optimization

The unified approach is token-efficient:
- **Before**: Multiple API calls (analysis → plan → code)
- **After**: Single comprehensive call
- **Savings**: ~40-60% fewer tokens

## Configuration

In `config.yaml`:
```yaml
gemini:
  model: "gemini-2.0-flash-exp"
  temperature: 0.7
  max_tokens: 8192
  timeout: 60

agent:
  gemini_threshold: 0.6  # Confidence threshold
  enable_learning: true
  fallback_to_gemini: true
```

## Custom Code Generation

Gemini automatically generates Python code for:
- Effects not in available tools
- Complex VFX operations
- Custom transitions
- Audio processing
- Image manipulation

Generated code uses:
- OpenCV (`cv2`)
- MoviePy
- NumPy
- Standard Python libraries

## Best Practices

1. **Multiple Media**: Upload all related files together for context
2. **Clear Prompts**: Be specific about desired outcome
3. **File Sizes**: Keep total upload under 100MB for speed
4. **Format**: Use common formats (MP4, MP3, PNG)
5. **Learning**: Review and approve successful edits for learning

## Troubleshooting

**"No valid media files"**
→ Check file paths and formats

**"File too large"**
→ Compress or split files (max 2GB per file)

**"API timeout"**
→ Reduce media count or file sizes

**"Parse error"**
→ Gemini response format issue, will retry

## API Rate Limits

- Minimum 1 second between requests
- Automatic rate limiting built-in
- File uploads processed sequentially
