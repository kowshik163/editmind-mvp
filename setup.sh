#!/bin/bash

# Quick Setup Script for EditMind MVP
# This script sets up everything needed for training

set -e  # Exit on error

echo "🚀 EditMind MVP - Quick Setup"
echo "=============================="
echo ""

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "   Python version: $python_version"

if ! python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"; then
    echo "❌ Error: Python 3.8 or higher required"
    exit 1
fi
echo "   ✅ Python version OK"
echo ""

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt
echo "   ✅ Dependencies installed"
echo ""

# Check for GPU
echo "🎮 Checking GPU availability..."
if python -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    gpu_name=$(python -c "import torch; print(torch.cuda.get_device_name(0))")
    vram=$(python -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f}')")
    echo "   ✅ GPU detected: $gpu_name"
    echo "   💾 VRAM: ${vram}GB"
else
    echo "   ⚠️  No GPU detected - will use CPU (slower training)"
fi
echo ""

# Create directories
echo "📁 Creating directories..."
mkdir -p data/datasets/synthetic
mkdir -p data/datasets/pexels
mkdir -p data/training_samples
mkdir -p models/student
mkdir -p models/checkpoints
mkdir -p logs/training
mkdir -p outputs
echo "   ✅ Directories created"
echo ""

# Check Gemini API key
echo "🔑 Checking Gemini API key..."
if [ -f .env ]; then
    if grep -q "GEMINI_API_KEY" .env; then
        echo "   ✅ API key found in .env"
    else
        echo "   ⚠️  No API key in .env - add GEMINI_API_KEY=your_key"
    fi
else
    echo "   ℹ️  Creating .env file..."
    echo "GEMINI_API_KEY=your_gemini_api_key_here" > .env
    echo "   ⚠️  Please edit .env and add your Gemini API key"
fi
echo ""

# Download sample video (optional)
echo "📹 Preparing video datasets..."
if [ ! "$(ls -A data/datasets/pexels 2>/dev/null)" ]; then
    echo "   ℹ️  No videos in data/datasets/pexels/"
    echo "   💡 Download free videos from: https://www.pexels.com/videos/"
    echo "   💡 Place them in: data/datasets/pexels/"
else
    video_count=$(ls data/datasets/pexels/*.{mp4,avi,mov,mkv} 2>/dev/null | wc -l || echo "0")
    echo "   ✅ Found $video_count videos in pexels folder"
fi
echo ""

# Summary
echo "=============================="
echo "✅ Setup Complete!"
echo "=============================="
echo ""
echo "📚 Next Steps:"
echo "   1. Add your Gemini API key to .env file"
echo "   2. (Optional) Download videos to data/datasets/pexels/"
echo "   3. Run training: python train_complete.py"
echo ""
echo "🎓 Training Options:"
echo "   - Quick test: python train_complete.py --num-synthetic 20 --num-real 5 --epochs 2"
echo "   - Full training: python train_complete.py --num-synthetic 50 --num-real 20 --epochs 3"
echo "   - Only synthetic: python train_complete.py --num-synthetic 100 --num-real 0"
echo ""
echo "📖 Documentation:"
echo "   - See docs/COMPLETE_TRAINING_GUIDE.md for detailed instructions"
echo "   - See data/datasets_config.py for available models and datasets"
echo ""
echo "🚀 Ready to train your AI video editor!"
