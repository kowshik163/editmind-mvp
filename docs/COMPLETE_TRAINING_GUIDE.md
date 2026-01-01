# Complete Training Guide for EditMind MVP

## 🚀 Quick Start (One Command Training)

```bash
# Complete training pipeline - generates synthetic data and trains model
python train_complete.py --num-synthetic 50 --num-real 20 --epochs 3
```

This single command will:
1. ✅ Generate 50 synthetic training videos
2. ✅ Process 20 real videos (from Pexels or your own)
3. ✅ Collect training data from Gemini teacher
4. ✅ Train local student model with distillation
5. ✅ Evaluate model and save to `./models/student/`

---

## 📦 Public Datasets & Models

### Vision Models (BLIP-2)
- **Low-end** (CPU/4GB VRAM): `Salesforce/blip-image-captioning-base` (990MB)
- **Mid-range** (8-16GB VRAM): `Salesforce/blip2-opt-2.7b` (5.4GB) ⭐ Recommended
- **High-end** (>16GB VRAM): `Salesforce/blip2-opt-6.7b` (13GB)

### LLM Planners
- **Ultra-light**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (2.2GB)
- **Recommended**: `microsoft/phi-2` (5.4GB) ⭐
- **Advanced**: `microsoft/Phi-3-mini-4k-instruct` (7.6GB)
- **High-quality**: `meta-llama/Meta-Llama-3-8B-Instruct` (16GB)

### Audio Models (Whisper)
- **Fast**: `openai/whisper-tiny` (152MB)
- **Balanced**: `openai/whisper-base` (290MB) ⭐
- **Quality**: `openai/whisper-small` (967MB)

### Video Datasets
1. **Pexels Videos** (Free): https://www.pexels.com/videos/
   - Free for commercial use
   - Download 50-100 diverse videos
   - Place in `./data/datasets/pexels/`

2. **MSR-VTT** (Research): https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/
   - 10k videos with captions
   - Good for video-text alignment

3. **YouTube-VOS** (Research): https://youtube-vos.org/
   - 4,453 high-quality videos
   - Object tracking and segmentation

4. **Synthetic Data** (Automatic):
   - Generated automatically by training script
   - 100% free, no download needed

---

## 🎬 Step-by-Step Training

### Step 1: Setup Environment

```bash
# Install dependencies
pip install torch transformers opencv-python moviepy pillow pydub pyyaml tqdm

# For GPU support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Step 2: Get Video Dataset

**Option A: Use Free Pexels Videos (Recommended)**
```bash
# Download 50-100 diverse videos from https://www.pexels.com/videos/
# Suggested categories: nature, people, urban, sports, food
# Place in: ./data/datasets/pexels/
```

**Option B: Use Your Own Videos**
```bash
# Place your videos in any folder
# Supported formats: .mp4, .avi, .mov, .mkv
```

**Option C: Use Only Synthetic Data**
```bash
python train_complete.py --skip-real --num-synthetic 100
```

### Step 3: Generate Synthetic Training Data

```bash
# Generate 100 synthetic examples (optional - training script does this automatically)
python scripts/generate_synthetic_data.py
```

This creates:
- ✅ Text overlay examples
- ✅ Video cutting examples
- ✅ Effect application examples (fade, speed, etc.)
- ✅ Clip merging examples
- ✅ Complex multi-operation examples

### Step 4: Run Complete Training

```bash
# Full training with default settings
python train_complete.py

# Custom configuration
python train_complete.py \
    --config config/config.yaml \
    --num-synthetic 50 \
    --num-real 20 \
    --epochs 3

# Skip synthetic data generation (if already generated)
python train_complete.py --skip-synthetic --num-real 30 --epochs 5

# CPU-only training (low-end hardware)
python train_complete.py --num-synthetic 20 --num-real 10 --epochs 2
```

### Step 5: Monitor Training

Training logs show:
```
🚀 Initializing Complete Training Pipeline...
🎮 GPU detected: NVIDIA GeForce RTX 3060
💾 VRAM: 12.0 GB
⚙️  Using mid_range configuration
📊 Peak VRAM: 8GB

📹 Step 1: Generating 50 synthetic videos...
✅ Generated 50 synthetic samples

📹 Step 2: Preparing real videos...
✅ Found 20 real videos

🔧 Step 3: Initializing AI components...
✅ Agent initialized
✅ Trainer initialized

🎓 Step 4: Collecting training data...
Processing videos: 100%|████████████| 70/70

🧠 Step 5: Training student model (3 epochs)...
Epoch 1/3: Loss=0.245 [████████████████████]
Epoch 2/3: Loss=0.189 [████████████████████]
Epoch 3/3: Loss=0.156 [████████████████████]
✅ Training completed successfully!

📊 Step 6: Evaluating model...
Test accuracy: 87.5%

🎉 TRAINING PIPELINE COMPLETED!
✅ Your AI video editor is ready to use!
```

---

## 🎛️ Hardware Configurations

### Low-End (CPU / <8GB VRAM)
```yaml
vision_model: Salesforce/blip-image-captioning-base
planner_model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
audio_model: openai/whisper-tiny
batch_size: 1
peak_vram: ~4GB
```

### Mid-Range (8-16GB VRAM) ⭐ Recommended
```yaml
vision_model: Salesforce/blip2-opt-2.7b
planner_model: microsoft/phi-2
audio_model: openai/whisper-base
batch_size: 4
peak_vram: ~8GB
```

### High-End (>16GB VRAM)
```yaml
vision_model: Salesforce/blip2-opt-6.7b
planner_model: meta-llama/Meta-Llama-3-8B-Instruct
audio_model: openai/whisper-small
batch_size: 8
peak_vram: ~20GB
```

**Auto-detection**: Training script automatically detects your hardware and configures optimal models!

---

## 📊 Training Customization

### Edit `config/config.yaml`

```yaml
# API Configuration
gemini:
  api_key: "your-api-key"

# Model Configuration (auto-configured by hardware)
vision_model: "Salesforce/blip2-opt-2.7b"
planner_model: "microsoft/phi-2"
audio_model: "openai/whisper-base"
clip_model: "openai/clip-vit-base-patch32"

# Training Parameters
batch_size: 4
learning_rate: 0.00005
num_epochs: 3

# Data Configuration
training_data_path: "./data/training_samples"
model_save_path: "./models/student"
```

### Advanced Training Options

```python
# In train_complete.py, you can customize:

# 1. Change dataset proportions
pipeline.run_complete_training(
    num_synthetic=100,  # More synthetic examples
    num_real=50,        # More real videos
    num_epochs=5        # More training iterations
)

# 2. Use only specific video types
synthetic_videos = [v for v in videos if 'text_overlay' in v]

# 3. Custom prompts for real videos
custom_prompts = [
    "Add cinematic fade effects",
    "Create a highlight reel by cutting boring parts",
    "Add engaging text overlays and transitions"
]
```

---

## 🧪 Verification After Training

```bash
# Test trained model
python verify_training.py

# Test on specific video
python main.py --video test_video.mp4 --prompt "Add fade effects" --local
```

Expected output:
```
✅ Model loaded successfully
✅ Can generate plans locally
✅ No errors in inference
📊 Model size: 5.4GB
🎯 Ready for production use
```

---

## 📈 Expected Training Time

| Dataset Size | Hardware | Time |
|-------------|----------|------|
| 50 videos | RTX 3060 | ~2-3 hours |
| 100 videos | RTX 4090 | ~1-2 hours |
| 50 videos | CPU only | ~8-12 hours |

Time breakdown:
- Data generation: 10-20 min
- Data collection: 60-80% of time
- Training: 20-30% of time
- Evaluation: 5-10 min

---

## 🔍 Troubleshooting

### Out of Memory (OOM)
```bash
# Use smaller batch size
python train_complete.py --num-synthetic 20 --num-real 10

# Use smaller models
# Edit config/config.yaml:
planner_model: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
```

### CUDA Errors
```bash
# Clear CUDA cache
python -c "import torch; torch.cuda.empty_cache()"

# Use CPU only
export CUDA_VISIBLE_DEVICES=""
python train_complete.py
```

### Slow Training
```bash
# Reduce dataset size
python train_complete.py --num-synthetic 30 --num-real 10 --epochs 2

# Use faster models
# Edit config/config.yaml:
audio_model: "openai/whisper-tiny"
```

### No Real Videos
```bash
# Train with only synthetic data
python train_complete.py --num-synthetic 100 --num-real 0
```

---

## 🎯 Next Steps After Training

1. **Test Your Model**
   ```bash
   python main.py --video your_video.mp4 --prompt "Edit this video" --local
   ```

2. **Compare with Gemini**
   ```bash
   # With Gemini (teacher)
   python main.py --video test.mp4 --prompt "Add effects"
   
   # With local model (student)
   python main.py --video test.mp4 --prompt "Add effects" --local
   ```

3. **Continue Training**
   ```bash
   # Process more videos to improve
   python train_complete.py --num-real 50 --epochs 5
   ```

4. **Deploy**
   ```bash
   # Your model is ready for production use
   # Located in: ./models/student/pytorch_model.bin
   ```

---

## 📚 Additional Resources

- **Model Hub**: https://huggingface.co/models
- **Pexels Videos**: https://www.pexels.com/videos/
- **MSR-VTT Dataset**: https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/
- **YouTube-VOS**: https://youtube-vos.org/

---

## ✅ Training Checklist

- [ ] Install dependencies (`pip install -r requirements.txt`)
- [ ] Get Gemini API key
- [ ] Download 20+ videos from Pexels or use your own
- [ ] Run: `python train_complete.py`
- [ ] Wait 2-4 hours for training
- [ ] Test: `python main.py --video test.mp4 --local`
- [ ] ✅ Your AI video editor is ready!

---

## 🎉 Success!

Once training completes, you'll have:
- ✅ Fully trained local AI video editor
- ✅ No need for Gemini API after training
- ✅ Fast, offline video editing
- ✅ Privacy-focused (runs locally)
- ✅ Cost-effective (no API fees)

**Congratulations! Your EditMind MVP is production-ready! 🚀**
