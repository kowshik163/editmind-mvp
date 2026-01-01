"""
Public Datasets Configuration
Lists publicly available datasets for training video editing AI
"""

# Video Editing Datasets - Simplified for Colab MVP
VIDEO_DATASETS = {
    'synthetic': {
        'name': 'Synthetic Generated Data',
        'description': 'Auto-generated videos using MoviePy',
        'url': 'scripts/generate_synthetic_data.py',
        'size': '~500MB for 100 videos',
        'license': 'Generated',
        'use_case': 'Quick MVP training without downloads',
        'priority': 'HIGH - Use for Colab MVP'
    },
    
    'pexels_videos': {
        'name': 'Pexels Free Videos (Small Sample)',
        'description': 'Download 10-20 short videos manually',
        'url': 'https://www.pexels.com/videos/',
        'size': '~100MB for 20 videos',
        'license': 'Free for commercial use',
        'use_case': 'Real-world video testing',
        'priority': 'MEDIUM - Optional for MVP'
    },
    
    'vimeo90k': {
        'name': 'Vimeo-90K',
        'description': 'High-quality video dataset for super-resolution',
        'url': 'http://toflow.csail.mit.edu/',
        'size': '~82GB',
        'license': 'Research use',
        'use_case': 'Video quality enhancement'
    }
}

# Synthetic Training Data Sources
SYNTHETIC_DATASETS = {
    'moviepy_synthetic': {
        'description': 'Generate synthetic editing scenarios using MoviePy',
        'method': 'Programmatic video generation',
        'examples': [
            'Create videos with cuts at random timestamps',
            'Apply various effects and track parameters',
            'Generate text overlays at different positions',
            'Merge multiple clips with transitions'
        ]
    },
    
    'opencv_synthetic': {
        'description': 'Generate synthetic videos with OpenCV',
        'method': 'Procedural video generation',
        'examples': [
            'Generate color gradients and patterns',
            'Create motion graphics',
            'Simulate camera movements',
            'Test effect parameters'
        ]
    }
}

# Pre-trained Models - Lightweight for Colab MVP
PRETRAINED_MODELS = {
    'vision_models': {
        'blip_base': {
            'name': 'Salesforce/blip-image-captioning-base',
            'size': '990MB',
            'parameters': '447M',
            'vram': '~2GB',
            'use': 'Video frame understanding (Colab recommended)',
            'license': 'MIT',
            'recommended': True
        },
        'clip_vit_b32': {
            'name': 'openai/clip-vit-base-patch32',
            'size': '600MB',
            'parameters': '151M',
            'vram': '~1GB',
            'use': 'Visual embeddings and scene similarity',
            'license': 'MIT',
            'recommended': True
        }
    },
    
    'audio_models': {
        'whisper_tiny': {
            'name': 'openai/whisper-tiny',
            'size': '152MB',
            'parameters': '39M',
            'vram': '~500MB',
            'use': 'Fast audio transcription (Colab recommended)',
            'license': 'MIT',
            'recommended': True
        },
        'whisper_base': {
            'name': 'openai/whisper-base',
            'size': '290MB',
            'parameters': '74M',
            'vram': '~1GB',
            'use': 'Balanced quality transcription',
            'license': 'MIT'
        }
    },
    
    'llm_planners': {
        'tinyllama': {
            'name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
            'size': '2.2GB',
            'parameters': '1.1B',
            'vram': '~3GB',
            'use': 'Fast plan generation (Colab recommended)',
            'license': 'Apache 2.0',
            'recommended': True
        },
        'phi2': {
            'name': 'microsoft/phi-2',
            'size': '5.4GB',
            'parameters': '2.7B',
            'vram': '~6GB',
            'use': 'Better reasoning (requires Colab Pro)',
            'license': 'MIT'
        }
        'tinyllama': {
            'name': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
            'size': '2.2GB',
            'parameters': '1.1B',
            'use': 'Ultra-lightweight planner',
            'license': 'Apache 2.0'
        }
    }
}

# Recommended Configurations by Hardware
HARDWARE_CONFIGS = {
    'colab_free': {
        'description': 'Google Colab Free Tier (T4 GPU, ~15GB VRAM)',
        'models': {
            'vision': 'Salesforce/blip-image-captioning-base',
            'audio': 'openai/whisper-tiny',
            'clip': 'openai/clip-vit-base-patch32',
            'planner': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'
        },
        'peak_vram': '6GB',
        'training_batch_size': 2,
        'num_synthetic_videos': 30,
        'num_real_videos': 10,
        'epochs': 2,
        'recommended': True
    },
    
    'colab_pro': {
        'description': 'Google Colab Pro (V100/A100, ~16-40GB VRAM)',
        'models': {
            'vision': 'Salesforce/blip-image-captioning-base',
            'audio': 'openai/whisper-base',
            'clip': 'openai/clip-vit-base-patch32',
            'planner': 'microsoft/phi-2'
        },
        'peak_vram': '10GB',
        'training_batch_size': 4,
        'num_synthetic_videos': 50,
        'num_real_videos': 20,
        'epochs': 3
    },
    
    'low_end': {
        'description': 'For systems with <8GB VRAM or CPU only',
        'models': {
            'vision': 'Salesforce/blip-image-captioning-base',
            'audio': 'openai/whisper-tiny',
            'clip': 'openai/clip-vit-base-patch32',
            'planner': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'
        },
        'peak_vram': '4GB',
        'training_batch_size': 1
    }
}

# Dataset Download Instructions
DOWNLOAD_INSTRUCTIONS = {
    'pexels': """
    1. Visit https://www.pexels.com/videos/
    2. Download 50-100 diverse videos (nature, people, urban, etc.)
    3. Place in ./data/datasets/pexels/
    4. Free for commercial use, no attribution required
    """,
    
    'synthetic': """
    1. Run: python scripts/generate_synthetic_data.py
    2. Generates 100 synthetic editing scenarios
    3. Automatically creates varied cuts, effects, and transitions
    4. Saves to ./data/datasets/synthetic/
    """,
    
    'msrvtt': """
    1. Visit https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/
    2. Request dataset access (for research)
    3. Download and extract to ./data/datasets/msrvtt/
    4. 10k videos with captions
    """,
    
    'youtube_vos': """
    1. Visit https://youtube-vos.org/dataset/download/
    2. Register and download dataset
    3. Extract to ./data/datasets/youtube_vos/
    4. 4,453 high-quality videos
    """
}
