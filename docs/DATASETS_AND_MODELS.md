# EditMind MVP - Public Datasets & Models Reference

## 🎯 Quick Start

```bash
# Complete setup and training in one command
python setup.bat  # Windows
python train_complete.py --num-synthetic 50 --num-real 20 --epochs 3
```

---

## 📦 Public Models (All Free & Open Source)

### 1. Vision Understanding Models

#### BLIP-2 (Recommended)
| Model | Size | VRAM | Parameters | Use Case |
|-------|------|------|------------|----------|
| [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base) | 990MB | 2GB | 250M | Lightweight, CPU-friendly |
| [Salesforce/blip2-opt-2.7b](https://huggingface.co/Salesforce/blip2-opt-2.7b) ⭐ | 5.4GB | 6GB | 2.7B | **Recommended for most users** |
| [Salesforce/blip2-opt-6.7b](https://huggingface.co/Salesforce/blip2-opt-6.7b) | 13GB | 14GB | 6.7B | High-quality, needs strong GPU |

**License**: MIT (Free for commercial use)

### 2. LLM Planner Models

| Model | Size | VRAM | Parameters | Best For |
|-------|------|------|------------|----------|
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | 2.2GB | 3GB | 1.1B | Ultra-fast, CPU/low VRAM |
| [microsoft/phi-2](https://huggingface.co/microsoft/phi-2) ⭐ | 5.4GB | 6GB | 2.7B | **Best balance** |
| [microsoft/Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) | 7.6GB | 8GB | 3.8B | Better reasoning |
| [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | 16GB | 18GB | 8B | Highest quality |

**Licenses**: 
- Phi models: MIT (Free for commercial use)
- TinyLlama: Apache 2.0
- Llama-3: Llama 3 Community License (Free for most uses)

### 3. Audio Processing Models

#### Whisper (OpenAI)
| Model | Size | VRAM | Parameters | Speed |
|-------|------|------|------------|-------|
| [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) | 152MB | 1GB | 39M | Ultra-fast |
| [openai/whisper-base](https://huggingface.co/openai/whisper-base) ⭐ | 290MB | 1GB | 74M | **Balanced** |
| [openai/whisper-small](https://huggingface.co/openai/whisper-small) | 967MB | 2GB | 244M | High quality |

**License**: MIT (Free for commercial use)

### 4. Visual Embedding Models

#### CLIP (OpenAI)
| Model | Size | VRAM | Use Case |
|-------|------|------|----------|
| [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) ⭐ | 600MB | 2GB | Scene detection, similarity |
| [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | 1.7GB | 4GB | High-quality embeddings |

**License**: MIT (Free for commercial use)

---

## 📹 Public Video Datasets

### 1. Pexels Videos (Recommended for MVP) ⭐

**URL**: https://www.pexels.com/videos/

**Details**:
- ✅ **Free for commercial use**
- ✅ **No attribution required**
- ✅ Thousands of high-quality videos
- ✅ Various categories: nature, people, urban, sports, etc.

**How to Use**:
```bash
# 1. Visit https://www.pexels.com/videos/
# 2. Download 50-100 diverse videos
# 3. Place in ./data/datasets/pexels/
# 4. Run training script
```

**Recommended Downloads**:
- 10 nature/landscape videos
- 10 people/portrait videos
- 10 urban/city videos
- 10 sports/action videos
- 10 food/product videos

### 2. MSR-VTT (Microsoft Research)

**URL**: https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/

**Details**:
- 10,000 web video clips
- 200,000 natural language descriptions
- ~40GB download size
- Research use only

**Use Case**: Video-text alignment, captioning

### 3. YouTube-VOS (Video Object Segmentation)

**URL**: https://youtube-vos.org/

**Details**:
- 4,453 high-resolution YouTube videos
- Object tracking annotations
- ~40GB download size
- CC BY 4.0 License

**Use Case**: Object tracking, segmentation

### 4. ActivityNet

**URL**: http://activity-net.org/

**Details**:
- 20,000 videos with 200 activity classes
- ~500GB download size
- Research use

**Use Case**: Action recognition, temporal understanding

### 5. Kinetics-700

**URL**: https://www.deepmind.com/open-source/kinetics

**Details**:
- Large-scale human action dataset
- 650,000 video clips
- ~650GB download size
- Research use

**Use Case**: Action classification

### 6. Vimeo-90K

**URL**: http://toflow.csail.mit.edu/

**Details**:
- 89,800 HD video clips
- ~82GB download size
- Research use

**Use Case**: Video quality enhancement, super-resolution

---

## 🎨 Synthetic Data Generation (Built-in)

**Generate automatically with training script**:

```bash
# Generates 100 synthetic training examples
python train_complete.py --num-synthetic 100
```

**What's Generated**:
- ✅ Text overlay examples (different positions)
- ✅ Video cutting examples (remove sections)
- ✅ Effect examples (fade, speed, resize)
- ✅ Merging examples (combine clips)
- ✅ Complex multi-operation examples

**Advantages**:
- 100% free
- No download needed
- Controlled examples
- Perfect labels
- Diverse scenarios

---

## 🎛️ Hardware-Optimized Configurations

### Budget Setup (<$500 GPU or CPU Only)
```yaml
Hardware: CPU or GTX 1650 (4GB VRAM)
Models:
  - Vision: Salesforce/blip-image-captioning-base
  - Planner: TinyLlama/TinyLlama-1.1B-Chat-v1.0
  - Audio: openai/whisper-tiny
  - CLIP: openai/clip-vit-base-patch32
Dataset: 50 synthetic + 10 Pexels videos
Training Time: ~8-10 hours
Total Download: ~3.5GB
```

### Mid-Range Setup ($500-$1000 GPU) ⭐
```yaml
Hardware: RTX 3060/4060 (8-12GB VRAM)
Models:
  - Vision: Salesforce/blip2-opt-2.7b
  - Planner: microsoft/phi-2
  - Audio: openai/whisper-base
  - CLIP: openai/clip-vit-base-patch32
Dataset: 50 synthetic + 20 Pexels videos
Training Time: ~2-3 hours
Total Download: ~12GB
Recommended: ✅ Best for most users
```

### High-End Setup (>$1000 GPU)
```yaml
Hardware: RTX 3090/4090 (>16GB VRAM)
Models:
  - Vision: Salesforce/blip2-opt-6.7b
  - Planner: meta-llama/Meta-Llama-3-8B-Instruct
  - Audio: openai/whisper-small
  - CLIP: openai/clip-vit-large-patch14
Dataset: 100 synthetic + 50 Pexels + MSR-VTT
Training Time: ~1-2 hours
Total Download: ~50GB
```

---

## 📥 Download Instructions

### 1. Setup Script (Automatic)
```bash
# Windows
setup.bat

# Linux/Mac
chmod +x setup.sh
./setup.sh
```

### 2. Install Models (Automatic)
Models download automatically during first training run via Hugging Face Hub.

### 3. Get Pexels Videos (Manual)
```bash
# 1. Visit https://www.pexels.com/videos/
# 2. Search for categories you want
# 3. Download videos (MP4 format recommended)
# 4. Place in: ./data/datasets/pexels/

# No signup required!
# No attribution required!
# Free for commercial use!
```

### 4. Alternative: Use Your Own Videos
```bash
# Place your videos in any folder
# Supported formats: .mp4, .avi, .mov, .mkv
# Then run:
python train_complete.py --video-dir your_folder
```

---

## 🚀 Quick Training Commands

### Start from Scratch
```bash
# Setup environment
pip install -r requirements.txt

# Run complete training (automatic model download)
python train_complete.py
```

### Custom Training
```bash
# Only synthetic data (no downloads needed)
python train_complete.py --num-synthetic 100 --num-real 0

# With your own videos
python train_complete.py --video-dir ./my_videos

# Fast testing
python train_complete.py --num-synthetic 20 --epochs 1
```

---

## 📊 Model Comparison

| Aspect | Budget | Mid-Range ⭐ | High-End |
|--------|--------|-------------|----------|
| Total VRAM | 4GB | 8GB | 20GB |
| Model Size | 3.5GB | 12GB | 35GB |
| Training Time | 8-10h | 2-3h | 1-2h |
| Quality | Good | Very Good | Excellent |
| Cost | $0-300 | $300-700 | $1000+ |
| Best For | Testing | Production | Research |

---

## ✅ License Summary

**All recommended models are commercially free**:
- ✅ BLIP-2: MIT License
- ✅ Phi-2: MIT License
- ✅ Whisper: MIT License
- ✅ CLIP: MIT License
- ✅ Pexels Videos: Free for commercial use

**You can**:
- ✅ Use for commercial products
- ✅ Modify and distribute
- ✅ Use in production
- ✅ No attribution required (except Pexels optional)

---

## 🔗 Quick Links

- **Hugging Face Models**: https://huggingface.co/models
- **Pexels Videos**: https://www.pexels.com/videos/
- **Training Guide**: [docs/COMPLETE_TRAINING_GUIDE.md](docs/COMPLETE_TRAINING_GUIDE.md)
- **Config Reference**: [data/datasets_config.py](data/datasets_config.py)

---

## 🎯 Recommended Quick Start

**For beginners**:
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download 20 videos from Pexels to ./data/datasets/pexels/

# 3. Train (uses mid-range config automatically)
python train_complete.py --num-synthetic 30 --num-real 20 --epochs 2

# 4. Test your model
python main.py --video test.mp4 --prompt "Add effects" --local
```

**Total time**: ~3-4 hours
**Total download**: ~12GB models + 2GB videos
**Result**: Fully trained local AI video editor

---

✅ **All models and datasets are free and open source!**
✅ **No paid APIs needed after training!**
✅ **Works completely offline!**
