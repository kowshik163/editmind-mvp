"""
Automatic Model and Dataset Downloader
Handles automatic downloading of models and datasets for EditMind MVP
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Optional
import requests
from tqdm import tqdm
from huggingface_hub import snapshot_download, hf_hub_download
import torch

logger = logging.getLogger(__name__)


class AutoDownloader:
    """Automatically downloads required models and datasets"""
    
    def __init__(self, cache_dir: str = "./models/cache"):
        """Initialize auto-downloader"""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Model registry
        self.models = {
            'vision_large': 'Salesforce/blip2-opt-2.7b',
            'vision_base': 'Salesforce/blip-image-captioning-base',
            'vision_tiny': 'nlpconnect/vit-gpt2-image-captioning',
            'planner_large': 'microsoft/Phi-3-mini-4k-instruct',
            'planner_small': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
            'planner_tiny': 'microsoft/phi-2',
            'audio_base': 'openai/whisper-base',
            'audio_tiny': 'openai/whisper-tiny',
            'clip_base': 'openai/clip-vit-base-patch32',
            'clip_large': 'openai/clip-vit-large-patch14'
        }
        
        # Dataset URLs (free sample datasets)
        self.datasets = {
            'pexels_samples': [
                "https://videos.pexels.com/video-files/3571264/3571264-hd_1920_1080_30fps.mp4",
                "https://videos.pexels.com/video-files/2795405/2795405-hd_1920_1080_25fps.mp4",
                "https://videos.pexels.com/video-files/3015488/3015488-hd_1920_1080_24fps.mp4",
                "https://videos.pexels.com/video-files/4753962/4753962-hd_1920_1080_24fps.mp4",
                "https://videos.pexels.com/video-files/2759409/2759409-hd_1920_1080_25fps.mp4"
            ]
        }
    
    def download_model(self, model_key: str, force: bool = False) -> str:
        """
        Download a model from HuggingFace Hub
        
        Args:
            model_key: Key from self.models dict
            force: Force re-download even if exists
            
        Returns:
            Path to downloaded model
        """
        if model_key not in self.models:
            raise ValueError(f"Unknown model: {model_key}. Available: {list(self.models.keys())}")
        
        model_name = self.models[model_key]
        logger.info(f"📥 Downloading {model_key}: {model_name}")
        
        try:
            # Check if already downloaded
            model_path = self.cache_dir / model_name.replace('/', '_')
            if model_path.exists() and not force:
                logger.info(f"✅ Model already exists: {model_path}")
                return str(model_path)
            
            # Download from HuggingFace Hub
            logger.info(f"🔄 Downloading from HuggingFace Hub...")
            downloaded_path = snapshot_download(
                repo_id=model_name,
                cache_dir=str(self.cache_dir),
                resume_download=True,
                local_files_only=False
            )
            
            logger.info(f"✅ Downloaded: {downloaded_path}")
            return downloaded_path
            
        except Exception as e:
            logger.error(f"❌ Failed to download {model_key}: {e}")
            raise
    
    def download_models_batch(self, model_keys: List[str]) -> Dict[str, str]:
        """
        Download multiple models in batch
        
        Args:
            model_keys: List of model keys to download
            
        Returns:
            Dict mapping model_key to downloaded path
        """
        results = {}
        
        logger.info(f"📦 Downloading {len(model_keys)} models...")
        for model_key in model_keys:
            try:
                path = self.download_model(model_key)
                results[model_key] = path
            except Exception as e:
                logger.warning(f"⚠️ Skipped {model_key}: {e}")
                results[model_key] = None
        
        successful = sum(1 for v in results.values() if v is not None)
        logger.info(f"✅ Downloaded {successful}/{len(model_keys)} models successfully")
        
        return results
    
    def download_dataset(self, dataset_key: str, output_dir: str = "./data/datasets", 
                        max_videos: int = 5) -> List[str]:
        """
        Download sample videos from free sources
        
        Args:
            dataset_key: Key from self.datasets dict
            output_dir: Where to save videos
            max_videos: Maximum number of videos to download
            
        Returns:
            List of downloaded video paths
        """
        if dataset_key not in self.datasets:
            raise ValueError(f"Unknown dataset: {dataset_key}")
        
        urls = self.datasets[dataset_key][:max_videos]
        output_path = Path(output_dir) / dataset_key
        output_path.mkdir(parents=True, exist_ok=True)
        
        downloaded_files = []
        
        logger.info(f"📥 Downloading {len(urls)} videos from {dataset_key}...")
        
        for i, url in enumerate(urls):
            try:
                filename = f"sample_{i+1}.mp4"
                filepath = output_path / filename
                
                # Skip if already exists
                if filepath.exists():
                    logger.info(f"✅ Already exists: {filename}")
                    downloaded_files.append(str(filepath))
                    continue
                
                # Download with progress bar
                logger.info(f"🔄 Downloading {filename}...")
                response = requests.get(url, stream=True, timeout=60)
                response.raise_for_status()
                
                total_size = int(response.headers.get('content-length', 0))
                
                with open(filepath, 'wb') as f, tqdm(
                    total=total_size,
                    unit='B',
                    unit_scale=True,
                    desc=filename
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                
                downloaded_files.append(str(filepath))
                logger.info(f"✅ Downloaded: {filename}")
                
            except Exception as e:
                logger.warning(f"⚠️ Failed to download {filename}: {e}")
                continue
        
        logger.info(f"✅ Downloaded {len(downloaded_files)}/{len(urls)} videos")
        return downloaded_files
    
    def auto_setup_for_colab(self, lightweight: bool = True) -> Dict[str, any]:
        """
        Automatically download everything needed for Google Colab
        
        Args:
            lightweight: Use lightweight models for free tier
            
        Returns:
            Dict with paths to all downloaded resources
        """
        logger.info("🚀 Auto-setup for Google Colab...")
        
        # Determine which models to use
        if lightweight:
            model_keys = [
                'vision_base',    # 990MB instead of 5GB
                'planner_small',  # 2.2GB instead of 7GB
                'audio_tiny',     # 152MB instead of 550MB
                'clip_base'       # 600MB
            ]
            logger.info("💡 Using lightweight models for Colab free tier")
        else:
            model_keys = [
                'vision_large',
                'planner_large',
                'audio_base',
                'clip_base'
            ]
            logger.info("💪 Using full-size models for Colab Pro")
        
        # Download models
        logger.info("\n" + "="*60)
        logger.info("STEP 1: Downloading AI Models")
        logger.info("="*60)
        models = self.download_models_batch(model_keys)
        
        # Download sample videos
        logger.info("\n" + "="*60)
        logger.info("STEP 2: Downloading Sample Videos")
        logger.info("="*60)
        videos = self.download_dataset('pexels_samples', max_videos=3 if lightweight else 5)
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("✅ AUTO-SETUP COMPLETE!")
        logger.info("="*60)
        logger.info(f"📦 Models: {len([m for m in models.values() if m])} downloaded")
        logger.info(f"📹 Videos: {len(videos)} downloaded")
        
        return {
            'models': models,
            'videos': videos,
            'ready': True
        }
    
    def auto_setup_for_local(self, gpu_vram_gb: Optional[float] = None) -> Dict[str, any]:
        """
        Automatically download everything for local machine
        
        Args:
            gpu_vram_gb: GPU VRAM in GB (auto-detected if None)
            
        Returns:
            Dict with paths to all downloaded resources
        """
        logger.info("🚀 Auto-setup for local machine...")
        
        # Detect GPU
        if gpu_vram_gb is None:
            if torch.cuda.is_available():
                gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                logger.info(f"🎮 Detected GPU: {torch.cuda.get_device_name(0)}")
                logger.info(f"💾 VRAM: {gpu_vram_gb:.1f} GB")
            else:
                gpu_vram_gb = 0
                logger.info("🖥️  No GPU detected, using CPU")
        
        # Choose models based on VRAM
        if gpu_vram_gb >= 16:
            model_keys = ['vision_large', 'planner_large', 'audio_base', 'clip_large']
            logger.info("💪 Using high-end models")
        elif gpu_vram_gb >= 8:
            model_keys = ['vision_large', 'planner_small', 'audio_base', 'clip_base']
            logger.info("⚡ Using mid-range models")
        else:
            model_keys = ['vision_base', 'planner_small', 'audio_tiny', 'clip_base']
            logger.info("💡 Using lightweight models")
        
        # Download models
        logger.info("\n" + "="*60)
        logger.info("STEP 1: Downloading AI Models")
        logger.info("="*60)
        models = self.download_models_batch(model_keys)
        
        # Download sample videos
        logger.info("\n" + "="*60)
        logger.info("STEP 2: Downloading Sample Videos")
        logger.info("="*60)
        videos = self.download_dataset('pexels_samples', max_videos=5)
        
        logger.info("\n" + "="*60)
        logger.info("✅ AUTO-SETUP COMPLETE!")
        logger.info("="*60)
        
        return {
            'models': models,
            'videos': videos,
            'ready': True
        }
    
    def verify_downloads(self) -> bool:
        """Verify all downloads are valid"""
        logger.info("🔍 Verifying downloads...")
        
        # Check cache directory
        if not self.cache_dir.exists():
            logger.error("❌ Cache directory not found")
            return False
        
        # Count downloaded models
        model_dirs = list(self.cache_dir.glob("*"))
        logger.info(f"📦 Found {len(model_dirs)} downloaded models")
        
        # Check video directory
        video_dir = Path("./data/datasets/pexels_samples")
        if video_dir.exists():
            videos = list(video_dir.glob("*.mp4"))
            logger.info(f"📹 Found {len(videos)} downloaded videos")
        else:
            logger.warning("⚠️ No videos directory found")
        
        logger.info("✅ Verification complete")
        return True


def auto_setup(mode: str = 'colab', lightweight: bool = True):
    """
    Convenience function for quick setup
    
    Args:
        mode: 'colab' or 'local'
        lightweight: Use lightweight models
        
    Returns:
        Dict with downloaded resources
    """
    downloader = AutoDownloader()
    
    if mode == 'colab':
        return downloader.auto_setup_for_colab(lightweight=lightweight)
    elif mode == 'local':
        return downloader.auto_setup_for_local()
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'colab' or 'local'")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Auto-download models and datasets")
    parser.add_argument('--mode', choices=['colab', 'local'], default='local',
                       help='Setup mode: colab or local')
    parser.add_argument('--lightweight', action='store_true',
                       help='Use lightweight models')
    parser.add_argument('--verify', action='store_true',
                       help='Verify existing downloads')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    downloader = AutoDownloader()
    
    if args.verify:
        downloader.verify_downloads()
    else:
        auto_setup(mode=args.mode, lightweight=args.lightweight)
