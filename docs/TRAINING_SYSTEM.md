# Training & Knowledge Distillation System

## Overview

EditMind MVP implements a **knowledge distillation** system where a local AI model (student) learns from Gemini 2.0 Flash (teacher) to process media independently. The student model provides continuous reasoning **before, during, and after** editing operations.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING PIPELINE                         │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Gemini 2.0 Flash (Teacher)                                  │
│         ↓                                                     │
│  Successful Edits                                            │
│         ↓                                                     │
│  Training Data Manager  ──→  [Samples Collection]           │
│         ↓                                                     │
│  Distillation Trainer   ──→  [Fine-tuning]                  │
│         ↓                                                     │
│  Local Models (Student)                                      │
│    • BLIP-2 (Vision-Language)                               │
│    • Whisper (Audio)                                         │
│    • CLIP (Visual Embeddings)                                │
│         ↓                                                     │
│  Independent Media Processing                                │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. Training Data Manager
**File:** `src/memory/training_data_manager.py`

Collects and stores successful edits as training samples:
- **Input:** User prompt + Media files
- **Teacher Output:** Gemini's analysis + editing plan
- **Execution Results:** Final output + confidence
- **Format:** JSON samples with metadata

**Key Features:**
- Automatic quality filtering (min confidence threshold)
- Intent classification (cutting, merging, effects, etc.)
- Export formats: JSONL, JSON for fine-tuning
- Statistics tracking

### 2. Local Media Reasoner
**File:** `src/memory/distillation.py` → `LocalMediaReasoner` class

Uses open-source models for independent media analysis:

#### Vision Models
- **BLIP-2** (`Salesforce/blip2-opt-2.7b`): Visual understanding and captioning
- **CLIP** (`openai/clip-vit-base-patch32`): Scene embeddings and similarity

#### Audio Models
- **Whisper** (`openai/whisper-base`): Speech transcription and audio analysis

#### Capabilities
- Frame-by-frame video analysis
- Scene change detection
- Audio transcription and energy detection
- Editing suggestions generation
- Real-time reasoning about operations

### 3. Distillation Trainer
**File:** `src/memory/distillation.py` → `DistillationTrainer` class

Implements knowledge distillation:
- Fine-tunes student models on teacher outputs
- Evaluates student performance
- Manages model checkpoints
- Tracks training metrics

### 4. Training Orchestrator
**File:** `src/memory/training_orchestrator.py`

Coordinates the complete training lifecycle:
- Decides when to use student vs teacher
- Records successful edits for training
- Triggers automatic training
- Manages student model deployment

## Three-Phase Reasoning

### Phase 1: Pre-Edit Analysis
**When:** Before consulting Gemini  
**Purpose:** Understand media content

```python
student_analysis = training_orchestrator.analyze_with_student(
    video_path=video_path,
    user_prompt=user_prompt
)
```

**Student Provides:**
- Visual content description
- Scene boundaries
- Audio transcription
- Initial editing suggestions

**Use Case:** Inform Gemini with local insights

---

### Phase 2: During-Edit Reasoning
**When:** After plan generation, before execution  
**Purpose:** Validate editing operations

```python
reasoning = local_reasoner.reason_about_edit(
    operation='cut_video',
    parameters={'start_time': 10, 'end_time': 20},
    video_analysis=student_analysis
)
```

**Student Provides:**
- Operation-specific recommendations
- Parameter adjustments
- Warnings about potential issues
- Scene-aware suggestions

**Example:**
```
Operation: cut_video
Reasoning:
  - Scene change detected at 15s - consider cutting there
  - Confidence: 0.85
```

---

### Phase 3: Post-Edit Validation
**When:** After execution completes  
**Purpose:** Verify output quality

```python
post_analysis = training_orchestrator.analyze_with_student(
    video_path=output_path,
    user_prompt=f"Validate: {user_prompt}"
)
```

**Student Provides:**
- Output quality assessment
- Comparison with original
- Success confidence score

---

## Training Workflow

### Automatic Training

1. **Data Collection**
   ```
   User Request → Gemini Analysis → Execution → Success?
                                                    ↓
                                              [Save Sample]
   ```

2. **Training Trigger**
   - Minimum samples reached (default: 20)
   - Scheduled interval (default: 24 hours)
   - Manual trigger

3. **Distillation**
   ```python
   trainer.distill_from_teacher(num_epochs=3)
   ```

4. **Deployment**
   - Student model updated
   - Confidence threshold adjusted
   - Gradual teacher reduction

### Manual Training

```python
# Train immediately
agent.train_local_model(num_epochs=3)

# Get training progress
stats = agent.get_training_stats()
print(f"Samples collected: {stats['total_samples']}")
print(f"Ready for training: {stats['ready_for_training']}")
```

## Model Strategy

### When to Use Student
- **Simple tasks:** Basic cuts, merges, text overlays
- **Medium complexity:** Standard effects, audio adjustments
- **High confidence:** When student shows > 70% confidence

### When to Use Teacher (Gemini)
- **Complex tasks:** Custom effects, multi-step operations
- **Low sample count:** < 10 training samples
- **Student uncertainty:** Confidence < 70%
- **New types of requests:** No similar examples

### Escalation Flow
```
User Request
    ↓
Try Student Analysis
    ↓
Confidence >= 70%? ─── No ──→ Use Gemini
    ↓ Yes
Use Student + Consult Gemini for Plan
    ↓
Execute with Student Reasoning
    ↓
Post-Validate with Student
    ↓
Record for Training
```

## Configuration

### config.yaml
```yaml
training:
  enabled: true
  data_path: "./data/training"
  model_save_path: "./models/student"
  save_successful_edits: true
  min_confidence_to_save: 0.8
  min_samples: 20
  auto_train: true
  train_interval_hours: 24
  
  # Models
  vision_model: "Salesforce/blip2-opt-2.7b"
  audio_model: "openai/whisper-base"
  clip_model: "openai/clip-vit-base-patch32"
  
  # Usage
  use_student_for_analysis: true
  student_confidence_threshold: 0.7
  always_use_teacher: false  # Set to true to disable student
```

## Training Data Format

### Sample Structure
```json
{
  "id": "abc123",
  "timestamp": "2024-01-15T10:30:00",
  "user_prompt": "Cut the first 10 seconds",
  "media_info": [
    {"path": "video.mp4", "type": "video"}
  ],
  "input": {
    "prompt": "Cut the first 10 seconds",
    "media_types": ["video"],
    "num_files": 1
  },
  "teacher_output": {
    "analysis": {...},
    "plan": {...}
  },
  "execution": {
    "success": true,
    "operations": ["cut_video"],
    "output_path": "output.mp4"
  },
  "confidence": 0.92,
  "intent_type": "cutting"
}
```

### Export for Fine-Tuning
```python
# Export as JSONL
data_manager.export_for_fine_tuning(
    output_file='./data/training_export.jsonl',
    format='jsonl'
)
```

## Performance Metrics

### Training Statistics
```python
stats = agent.get_training_stats()

# Output:
{
  'total_samples': 45,
  'samples_by_type': {
    'cutting': 15,
    'effects': 12,
    'merging': 8,
    'audio': 6,
    'complex': 4
  },
  'high_confidence_samples': 38,
  'ready_for_training': True,
  'student_enabled': True,
  'min_samples_needed': 20
}
```

### Student Evaluation
```python
results = orchestrator.evaluate_student_performance(test_videos)

# Output:
{
  'analyzed': 10,
  'successful': 9,
  'failed': 1,
  'avg_confidence': 0.82
}
```

## Benefits

1. **Reduced API Costs:** Less frequent Gemini calls
2. **Faster Processing:** Local models run instantly
3. **Continuous Learning:** Improves with every successful edit
4. **Privacy:** Media can be analyzed locally
5. **Offline Capability:** Basic analysis without internet

## Future Enhancements

1. **Multi-Modal Fusion:** Combine vision + audio for better understanding
2. **Active Learning:** Request labels for uncertain cases
3. **Model Compression:** Smaller, faster student models
4. **Real-Time Training:** Update models during runtime
5. **Federated Learning:** Learn from multiple users

## Usage Examples

### Basic Usage with Training
```python
from src.agent.main_agent import MainAgent

# Initialize
agent = MainAgent()
agent.initialize_components()

# Process request (student analyzes automatically)
result = agent.process_request(
    user_prompt="Add a fade effect to the video",
    media_paths="input.mp4"
)

# Check training progress
stats = agent.get_training_stats()
print(f"Collected {stats['total_samples']} training samples")
```

### Manual Training
```python
# Trigger training manually
agent.train_local_model(num_epochs=5)

# Evaluate performance
test_videos = ['test1.mp4', 'test2.mp4', 'test3.mp4']
results = agent.training_orchestrator.evaluate_student_performance(test_videos)
print(f"Student success rate: {results['successful']}/{results['analyzed']}")
```

### Export Training Data
```python
from src.memory.training_data_manager import TrainingDataManager

manager = TrainingDataManager()

# Export for external fine-tuning
manager.export_for_fine_tuning(
    output_file='./training_data.jsonl',
    format='jsonl'
)

# Get specific samples
samples = manager.get_training_dataset(
    intent_type='effects',
    min_confidence=0.9,
    limit=50
)
```

## Troubleshooting

### Student Model Not Loading
```
Error: Failed to load models: No module named 'transformers'
Solution: pip install transformers torch
```

### Insufficient Training Data
```
Warning: Only 5 training samples available
Solution: Process more requests or lower min_samples in config
```

### Low Student Confidence
```
Student confidence: 0.45 (threshold: 0.7)
Action: Falls back to Gemini automatically
```

### CUDA Out of Memory
```
Error: CUDA out of memory
Solution: Use CPU mode or smaller models:
  vision_model: "Salesforce/blip2-opt-2.7b" → "Salesforce/blip-base"
```

## Open-Source Models Used

| Component | Model | Size | Purpose |
|-----------|-------|------|---------|
| Vision-Language | BLIP-2 (OPT-2.7B) | 2.7B params | Video understanding |
| Vision-Language | BLIP-Base | 250M params | Lightweight option |
| Visual Embeddings | CLIP ViT-B/32 | 151M params | Scene similarity |
| Audio | Whisper Base | 74M params | Speech transcription |
| Audio | Whisper Tiny | 39M params | Lightweight option |

All models are from HuggingFace Transformers and are free for commercial use.
