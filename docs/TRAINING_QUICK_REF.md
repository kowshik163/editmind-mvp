# Training System Quick Reference

## Setup

```bash
# Install dependencies
pip install transformers torch pillow librosa schedule

# Configure training in config.yaml
training:
  enabled: true
  use_student_for_analysis: true
  min_samples: 20
```

## Basic Usage

### 1. Initialize with Training
```python
from src.agent.main_agent import MainAgent

agent = MainAgent()
agent.initialize_components()  # Loads training orchestrator automatically
```

### 2. Process Requests (Auto-Training)
```python
# Student analyzes, Gemini plans, execution happens, training data saved
result = agent.process_request(
    user_prompt="Add fade effect",
    media_paths="video.mp4"
)

# Student analysis included in result
print(result.get('post_edit_analysis'))
```

### 3. Check Training Progress
```python
stats = agent.get_training_stats()
print(f"Samples: {stats['total_samples']}")
print(f"Ready: {stats['ready_for_training']}")
```

### 4. Manual Training
```python
# Train when you have enough data
agent.train_local_model(num_epochs=3)
```

## Three-Phase Reasoning

### Phase 1: Pre-Edit
```python
# Happens automatically in process_request()
# Or manually:
student_result = agent.training_orchestrator.analyze_with_student(
    video_path="video.mp4",
    user_prompt="Analyze this"
)

print(student_result['analysis']['visual_analysis'])
print(student_result['analysis']['scene_understanding'])
print(student_result['analysis']['audio_analysis'])
```

### Phase 2: During-Edit
```python
# Happens automatically for each operation
# Or manually:
reasoning = agent.training_orchestrator.local_reasoner.reason_about_edit(
    operation='cut_video',
    parameters={'start_time': 5, 'end_time': 15},
    video_analysis=student_analysis
)

print(reasoning['recommendations'])
print(reasoning['confidence'])
```

### Phase 3: Post-Edit
```python
# Happens automatically after successful execution
# Included in result['post_edit_analysis']
```

## Training Data Management

### Export Training Data
```python
from src.memory.training_data_manager import TrainingDataManager

manager = TrainingDataManager()

# Export for fine-tuning
manager.export_for_fine_tuning(
    output_file='training_data.jsonl',
    format='jsonl'
)
```

### Get Specific Samples
```python
# Filter by intent type
samples = manager.get_training_dataset(
    intent_type='effects',
    min_confidence=0.9,
    limit=50
)

# Get statistics
stats = manager.get_statistics()
```

## Configuration

### Enable/Disable Student
```yaml
# config/config.yaml
training:
  use_student_for_analysis: true  # Use student for pre-analysis
  always_use_teacher: false        # Set true to disable student
  student_confidence_threshold: 0.7
```

### Model Selection
```yaml
training:
  vision_model: "Salesforce/blip2-opt-2.7b"  # Or blip2-base (lighter)
  audio_model: "openai/whisper-base"          # Or whisper-tiny
  clip_model: "openai/clip-vit-base-patch32"
```

### Training Settings
```yaml
training:
  min_samples: 20              # Samples needed before training
  auto_train: true             # Auto-trigger training
  train_interval_hours: 24     # Training frequency
  min_confidence_to_save: 0.8  # Only save high-quality samples
```

## API Reference

### MainAgent Methods

```python
# Initialize
agent = MainAgent()
agent.initialize_components()

# Process request (full three-phase reasoning)
result = agent.process_request(user_prompt, media_paths)

# Get training stats
stats = agent.get_training_stats()

# Train manually
agent.train_local_model(num_epochs=3)
```

### TrainingOrchestrator Methods

```python
orchestrator = agent.training_orchestrator

# Check if should use student
should_use = orchestrator.should_use_student('medium')

# Analyze with student
result = orchestrator.analyze_with_student(video_path, prompt)

# Record successful edit
orchestrator.record_successful_edit(
    user_prompt, media_info, gemini_analysis, 
    gemini_plan, execution_result, confidence
)

# Train student
orchestrator.train_student(num_epochs=3)

# Evaluate
results = orchestrator.evaluate_student_performance(test_videos)
```

### LocalMediaReasoner Methods

```python
reasoner = orchestrator.local_reasoner

# Analyze video
analysis = reasoner.analyze_video(
    video_path="video.mp4",
    num_frames=8,
    analyze_audio=True
)

# Reason about operation
reasoning = reasoner.reason_about_edit(
    operation='cut_video',
    parameters={'start_time': 5},
    video_analysis=analysis
)
```

### TrainingDataManager Methods

```python
from src.memory.training_data_manager import TrainingDataManager

manager = TrainingDataManager()

# Add sample
manager.add_training_sample(
    user_prompt, media_info, gemini_analysis,
    gemini_plan, execution_result, confidence
)

# Get dataset
samples = manager.get_training_dataset(
    intent_type='effects',
    min_confidence=0.9
)

# Export
manager.export_for_fine_tuning('data.jsonl', format='jsonl')

# Statistics
stats = manager.get_statistics()
```

## Common Patterns

### Pattern 1: Auto-Training Workflow
```python
agent = MainAgent()
agent.initialize_components()

# Process many videos
for video in videos:
    result = agent.process_request(
        user_prompt=prompts[video],
        media_paths=video
    )
    # Training data collected automatically

# Check progress
if agent.get_training_stats()['ready_for_training']:
    agent.train_local_model()
```

### Pattern 2: Manual Student Analysis
```python
# Analyze before editing
analysis = agent.training_orchestrator.analyze_with_student(
    video_path="video.mp4",
    user_prompt="Analyze content"
)

# Use analysis to inform your decisions
if analysis['confidence'] > 0.8:
    scenes = analysis['analysis']['scene_understanding']['num_scenes']
    print(f"Detected {scenes} scenes")
```

### Pattern 3: Operation Validation
```python
# Check if operation is suitable
reasoning = reasoner.reason_about_edit(
    operation='apply_effect',
    parameters={'effect_type': 'blur'},
    video_analysis=analysis
)

if reasoning['confidence'] > 0.7:
    # Execute operation
    pass
else:
    # Try different approach
    pass
```

### Pattern 4: Export and Fine-Tune
```python
# Collect data
for _ in range(100):
    agent.process_request(prompt, video)

# Export
manager = TrainingDataManager()
manager.export_for_fine_tuning('data.jsonl')

# Fine-tune externally (e.g., with HuggingFace Trainer)
# Then update model paths in config
```

## Troubleshooting

### Student Not Loading
```python
# Check if initialized
if not agent.training_orchestrator:
    print("Training orchestrator failed to initialize")
    print("Check: pip install transformers torch")
```

### Insufficient Training Data
```python
stats = agent.get_training_stats()
if not stats['ready_for_training']:
    needed = stats['min_samples_needed'] - stats['total_samples']
    print(f"Need {needed} more samples")
```

### Low Confidence
```python
# Student falls back to Gemini automatically
result = agent.process_request(prompt, video)

# Check if Gemini was used
if 'gemini' in result.get('plan', {}).get('source', ''):
    print("Gemini was consulted (student uncertain)")
```

### Memory Issues
```python
# Use smaller models
training:
  vision_model: "Salesforce/blip-base"  # Instead of blip2-opt-2.7b
  audio_model: "openai/whisper-tiny"     # Instead of whisper-base
```

## Performance Tips

1. **GPU Acceleration**: Install `torch` with CUDA for 10x faster inference
2. **Batch Processing**: Process multiple videos to collect training data faster
3. **Model Caching**: Models loaded once, reused for all requests
4. **Confidence Threshold**: Adjust `student_confidence_threshold` based on quality needs
5. **Auto-Training**: Enable `auto_train` to train while you sleep

## Monitoring

```python
# Check model usage
stats = agent.get_stats()
print(f"Gemini consultations: {stats['gemini_consultations']}")

# Check training progress
training_stats = agent.get_training_stats()
print(f"Training samples: {training_stats['total_samples']}")
print(f"By type: {training_stats['samples_by_type']}")

# Evaluate student
test_videos = ['test1.mp4', 'test2.mp4']
results = orchestrator.evaluate_student_performance(test_videos)
print(f"Success rate: {results['successful']}/{results['analyzed']}")
```

## Next Steps

1. Read [TRAINING_SYSTEM.md](TRAINING_SYSTEM.md) for detailed documentation
2. Run `python demo_training.py` to see system in action
3. Configure models in `config/config.yaml`
4. Process 20+ videos to collect training data
5. Train student model and reduce API costs!
