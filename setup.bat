@echo off
REM Quick Setup Script for EditMind MVP (Windows)
REM This script sets up everything needed for training

echo.
echo ========================================
echo   EditMind MVP - Quick Setup (Windows)
echo ========================================
echo.

REM Check Python
echo [1/6] Checking Python version...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.8 or higher
    pause
    exit /b 1
)
python --version
echo    OK: Python found
echo.

REM Install dependencies
echo [2/6] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo    OK: Dependencies installed
echo.

REM Check GPU
echo [3/6] Checking GPU availability...
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
python -c "import torch; print('VRAM:', f'{torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f}GB' if torch.cuda.is_available() else 'N/A')" 2>nul
echo.

REM Create directories
echo [4/6] Creating directories...
if not exist "data\datasets\synthetic" mkdir data\datasets\synthetic
if not exist "data\datasets\pexels" mkdir data\datasets\pexels
if not exist "data\training_samples" mkdir data\training_samples
if not exist "models\student" mkdir models\student
if not exist "models\checkpoints" mkdir models\checkpoints
if not exist "logs\training" mkdir logs\training
if not exist "outputs" mkdir outputs
echo    OK: Directories created
echo.

REM Check API key
echo [5/6] Checking Gemini API key...
if exist ".env" (
    findstr /C:"GEMINI_API_KEY" .env >nul
    if errorlevel 1 (
        echo    WARNING: No API key in .env - add GEMINI_API_KEY=your_key
    ) else (
        echo    OK: API key found in .env
    )
) else (
    echo GEMINI_API_KEY=your_gemini_api_key_here > .env
    echo    INFO: Created .env file - please add your Gemini API key
)
echo.

REM Check videos
echo [6/6] Checking video datasets...
if exist "data\datasets\pexels\*.mp4" (
    echo    OK: Videos found in pexels folder
) else (
    echo    INFO: No videos in data\datasets\pexels\
    echo    TIP: Download free videos from: https://www.pexels.com/videos/
    echo    TIP: Place them in: data\datasets\pexels\
)
echo.

REM Summary
echo ========================================
echo   Setup Complete!
echo ========================================
echo.
echo Next Steps:
echo   1. Add your Gemini API key to .env file
echo   2. (Optional) Download videos to data\datasets\pexels\
echo   3. Run training: python train_complete.py
echo.
echo Training Options:
echo   - Quick test: python train_complete.py --num-synthetic 20 --num-real 5 --epochs 2
echo   - Full training: python train_complete.py --num-synthetic 50 --num-real 20 --epochs 3
echo   - Only synthetic: python train_complete.py --num-synthetic 100 --num-real 0
echo.
echo Documentation:
echo   - See docs\COMPLETE_TRAINING_GUIDE.md for detailed instructions
echo   - See data\datasets_config.py for available models and datasets
echo.
echo Ready to train your AI video editor!
echo.
pause
