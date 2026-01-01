"""
Complete Training Script for EditMind MVP
Single script that handles everything from data preparation to model training

Usage:
    python train_complete.py --config config/config.yaml --num_videos 50
"""

import os
import sys
import yaml
import argparse
import logging
from pathlib import Path
from typing import List, Dict
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent.main_agent import VideoEditingAgent
from src.memory.distillation import DistillationTrainer, LocalMediaReasoner
from src.memory.training_data_manager import TrainingDataManager
from src.utils.auto_download import AutoDownloader
from data.datasets_config import PRETRAINED_MODELS, HARDWARE_CONFIGS
from scripts.generate_synthetic_data import SyntheticDataGenerator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CompleteTrainingPipeline:
    """
    Complete training pipeline that handles:
    1. Dataset preparation (synthetic + real videos)
    2. Model initialization and configuration
    3. Data collection from Gemini teacher
    4. Distillation and training
    5. Model evaluation and saving
    """
    
    def __init__(self, config_path: str, auto_download: bool = True):
        """Initialize training pipeline"""
        logger.info("🚀 Initializing Complete Training Pipeline...")
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup directories
        self.setup_directories()
        
        # Auto-download models and datasets if requested
        if auto_download:
            self.auto_download_resources()
        
        # Detect hardware and configure models
        self.configure_hardware()
        
        # Initialize components
        self.agent = None
        self.trainer = None
        self.data_manager = None
        
        logger.info("✅ Pipeline initialized successfully")
    
    def setup_directories(self):
        """Create necessary directories"""
        directories = [
            './data/datasets/synthetic',
            './data/datasets/pexels',
            './data/training_samples',
            './models/student',
            './models/checkpoints',
            './logs/training'
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
        
        logger.info("📁 Directories created")
    
    def auto_download_resources(self):
        """Auto-download required models and sample datasets"""
        logger.info("\n🚀 Auto-downloading models and datasets...")
        logger.info("="*60)
        
        downloader = AutoDownloader()
        
        # Determine if running on Colab or local
        try:
            import google.colab
            is_colab = True
        except:
            is_colab = False
        
        if is_colab:
            logger.info("📱 Detected Google Colab environment")
            result = downloader.auto_setup_for_colab(lightweight=True)
        else:
            logger.info("💻 Detected local environment")
            result = downloader.auto_setup_for_local()
        
        if result['ready']:
            logger.info("✅ Auto-download complete!")
            logger.info(f"   Models: {len([m for m in result['models'].values() if m])}")
            logger.info(f"   Videos: {len(result['videos'])}")
        else:
            logger.warning("⚠️  Some downloads may have failed")
        
        logger.info("="*60)
    
    def configure_hardware(self):
        """Detect hardware and configure optimal models"""
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info(f"🎮 GPU detected: {torch.cuda.get_device_name(0)}")
            logger.info(f"💾 VRAM: {vram_gb:.1f} GB")
            
            if vram_gb < 8:
                config_type = 'low_end'
            elif vram_gb < 16:
                config_type = 'mid_range'
            else:
                config_type = 'high_end'
        else:
            logger.info("🖥️  No GPU detected, using CPU")
            config_type = 'low_end'
        
        # Update config with optimal models
        hardware_config = HARDWARE_CONFIGS[config_type]
        logger.info(f"⚙️  Using {config_type} configuration")
        logger.info(f"📊 Peak VRAM: {hardware_config['peak_vram']}")
        
        self.config['vision_model'] = hardware_config['models']['vision']
        self.config['audio_model'] = hardware_config['models']['audio']
        self.config['clip_model'] = hardware_config['models']['clip']
        self.config['planner_model'] = hardware_config['models']['planner']
        self.config['batch_size'] = hardware_config['training_batch_size']
        
        logger.info(f"🤖 Models configured:")
        for model_type, model_name in hardware_config['models'].items():
            logger.info(f"  - {model_type}: {model_name}")
    
    def generate_synthetic_data(self, num_samples: int = 100):
        """Generate synthetic training data"""
        logger.info(f"\n📹 Step 1: Generating {num_samples} synthetic videos...")
        
        generator = SyntheticDataGenerator(
            output_dir="./data/datasets/synthetic"
        )
        
        labels = generator.generate_dataset(num_samples=num_samples)
        
        logger.info(f"✅ Generated {len(labels)} synthetic samples")
        return labels
    
    def prepare_real_videos(self, video_dir: str = "./data/datasets/pexels") -> List[str]:
        """Prepare real video dataset"""
        logger.info(f"\n📹 Step 2: Preparing real videos from {video_dir}...")
        
        video_dir_path = Path(video_dir)
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        
        video_files = []
        for ext in video_extensions:
            video_files.extend(list(video_dir_path.glob(f"*{ext}")))
        
        if len(video_files) == 0:
            logger.warning(f"⚠️  No videos found in {video_dir}")
            logger.info("💡 Download free videos from https://www.pexels.com/videos/")
            logger.info(f"   and place them in {video_dir}")
        else:
            logger.info(f"✅ Found {len(video_files)} real videos")
        
        return [str(f) for f in video_files]
    
    def initialize_components(self):
        """Initialize agent, trainer, and data manager"""
        logger.info("\n🔧 Step 3: Initializing AI components...")
        
        # Initialize agent
        self.agent = VideoEditingAgent(self.config)
        logger.info("✅ Agent initialized")
        
        # Initialize trainer
        local_reasoner = LocalMediaReasoner(self.config)
        self.trainer = DistillationTrainer(
            config=self.config,
            local_reasoner=local_reasoner
        )
        logger.info("✅ Trainer initialized")
        
        # Initialize data manager
        self.data_manager = TrainingDataManager(
            storage_path=self.config.get('training_data_path', './data/training_samples')
        )
        logger.info("✅ Data manager initialized")
    
    def collect_training_data(self, video_files: List[str], prompts: List[str]):
        """
        Collect training data by processing videos with Gemini
        and recording all interactions
        """
        logger.info(f"\n🎓 Step 4: Collecting training data from {len(video_files)} videos...")
        
        training_samples = []
        
        for idx, (video_path, prompt) in enumerate(tqdm(
            zip(video_files, prompts),
            total=len(video_files),
            desc="Processing videos"
        )):
            try:
                logger.info(f"\n📹 Processing video {idx+1}/{len(video_files)}: {Path(video_path).name}")
                logger.info(f"💬 Prompt: {prompt}")
                
                # Process with agent (this collects training data automatically)
                result = self.agent.process_request(video_path, prompt)
                
                if result.get('success'):
                    logger.info(f"✅ Successfully processed video {idx+1}")
                    training_samples.append(result)
                else:
                    logger.warning(f"⚠️  Failed to process video {idx+1}: {result.get('error')}")
                
                # Save checkpoint every 10 videos
                if (idx + 1) % 10 == 0:
                    self._save_checkpoint(idx + 1)
                
            except Exception as e:
                logger.error(f"❌ Error processing video {idx+1}: {str(e)}")
                continue
        
        logger.info(f"\n✅ Collected {len(training_samples)} training samples")
        return training_samples
    
    def train_student_model(self, num_epochs: int = 3):
        """
        Distill knowledge from Gemini to local student model
        """
        logger.info(f"\n🧠 Step 5: Training student model ({num_epochs} epochs)...")
        
        # Load training samples
        training_samples = self.data_manager.load_all_samples()
        
        if len(training_samples) == 0:
            logger.error("❌ No training samples found!")
            logger.info("💡 Run data collection step first")
            return False
        
        logger.info(f"📚 Training with {len(training_samples)} samples")
        
        # Start distillation training
        try:
            self.trainer.distill_from_teacher(
                training_samples=training_samples,
                num_epochs=num_epochs,
                batch_size=self.config.get('batch_size', 4)
            )
            
            logger.info("✅ Training completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Training failed: {str(e)}")
            return False
    
    def evaluate_model(self, test_videos: List[str]):
        """
        Evaluate trained model on test videos
        """
        logger.info(f"\n📊 Step 6: Evaluating model on {len(test_videos)} test videos...")
        
        results = {
            'total': len(test_videos),
            'success': 0,
            'failed': 0,
            'details': []
        }
        
        for idx, video_path in enumerate(test_videos):
            try:
                logger.info(f"\n🧪 Testing video {idx+1}/{len(test_videos)}")
                
                # Generate prompt
                prompt = f"Edit this video: add fade effects and improve quality"
                
                # Process with local model
                result = self.agent.process_request(video_path, prompt, use_local=True)
                
                if result.get('success'):
                    results['success'] += 1
                    logger.info(f"✅ Test {idx+1} passed")
                else:
                    results['failed'] += 1
                    logger.warning(f"⚠️  Test {idx+1} failed")
                
                results['details'].append({
                    'video': Path(video_path).name,
                    'success': result.get('success'),
                    'error': result.get('error')
                })
                
            except Exception as e:
                results['failed'] += 1
                logger.error(f"❌ Test {idx+1} error: {str(e)}")
        
        # Print summary
        accuracy = (results['success'] / results['total']) * 100 if results['total'] > 0 else 0
        logger.info(f"\n📊 Evaluation Results:")
        logger.info(f"  Total tests: {results['total']}")
        logger.info(f"  Passed: {results['success']}")
        logger.info(f"  Failed: {results['failed']}")
        logger.info(f"  Accuracy: {accuracy:.1f}%")
        
        return results
    
    def _save_checkpoint(self, step: int):
        """Save training checkpoint"""
        checkpoint_dir = Path("./models/checkpoints")
        checkpoint_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
        
        try:
            # Save current state
            torch.save({
                'step': step,
                'config': self.config,
                'data_manager': self.data_manager.get_stats()
            }, checkpoint_path)
            
            logger.info(f"💾 Checkpoint saved: {checkpoint_path}")
        except Exception as e:
            logger.warning(f"⚠️  Failed to save checkpoint: {str(e)}")
    
    def run_complete_training(
        self,
        num_synthetic: int = 50,
        num_real: int = 20,
        num_epochs: int = 3
    ):
        """
        Run complete training pipeline from start to finish
        
        Args:
            num_synthetic: Number of synthetic videos to generate
            num_real: Number of real videos to process
            num_epochs: Number of training epochs
        """
        logger.info("\n" + "="*80)
        logger.info("🎬 EDITMIND MVP - COMPLETE TRAINING PIPELINE")
        logger.info("="*80)
        
        try:
            # Step 1: Generate synthetic data
            synthetic_labels = self.generate_synthetic_data(num_samples=num_synthetic)
            synthetic_videos = [
                str(Path("./data/datasets/synthetic") / f"{label['video_id']}.mp4")
                for label in synthetic_labels
            ]
            synthetic_prompts = [label['prompt'] for label in synthetic_labels]
            
            # Step 2: Prepare real videos
            real_videos = self.prepare_real_videos()
            
            # Limit to requested number
            if len(real_videos) > num_real:
                real_videos = real_videos[:num_real]
            
            # Generate prompts for real videos
            real_prompts = [
                "Edit this video: add fade in and fade out effects",
                "Cut the video to remove boring parts",
                "Add text overlay with title and description",
                "Improve video quality and add smooth transitions",
                "Merge clips and add background music"
            ] * (len(real_videos) // 5 + 1)
            real_prompts = real_prompts[:len(real_videos)]
            
            # Combine datasets
            all_videos = synthetic_videos + real_videos
            all_prompts = synthetic_prompts + real_prompts
            
            logger.info(f"\n📊 Dataset Summary:")
            logger.info(f"  Synthetic videos: {len(synthetic_videos)}")
            logger.info(f"  Real videos: {len(real_videos)}")
            logger.info(f"  Total videos: {len(all_videos)}")
            
            # Step 3: Initialize components
            self.initialize_components()
            
            # Step 4: Collect training data
            training_samples = self.collect_training_data(all_videos, all_prompts)
            
            if len(training_samples) < 10:
                logger.error("❌ Insufficient training data collected!")
                return False
            
            # Step 5: Train student model
            success = self.train_student_model(num_epochs=num_epochs)
            
            if not success:
                logger.error("❌ Training failed!")
                return False
            
            # Step 6: Evaluate model
            # Use 20% of videos for testing
            test_size = max(1, len(all_videos) // 5)
            test_videos = all_videos[-test_size:]
            
            evaluation_results = self.evaluate_model(test_videos)
            
            # Final summary
            logger.info("\n" + "="*80)
            logger.info("🎉 TRAINING PIPELINE COMPLETED!")
            logger.info("="*80)
            logger.info(f"\n📊 Final Statistics:")
            logger.info(f"  Training samples: {len(training_samples)}")
            logger.info(f"  Training epochs: {num_epochs}")
            logger.info(f"  Test accuracy: {(evaluation_results['success']/evaluation_results['total']*100):.1f}%")
            logger.info(f"  Model saved to: ./models/student/")
            logger.info("\n✅ Your AI video editor is ready to use!")
            
            return True
            
        except Exception as e:
            logger.error(f"\n❌ Training pipeline failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Complete Training Pipeline for EditMind MVP")
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--num-synthetic',
        type=int,
        default=50,
        help='Number of synthetic videos to generate'
    )
    
    parser.add_argument(
        '--num-real',
        type=int,
        default=20,
        help='Number of real videos to process'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=3,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--skip-synthetic',
        action='store_true',
        help='Skip synthetic data generation'
    )
    
    args = parser.parse_args()
    
    # Create and run pipeline
    pipeline = CompleteTrainingPipeline(config_path=args.config)
    
    num_synthetic = 0 if args.skip_synthetic else args.num_synthetic
    
    success = pipeline.run_complete_training(
        num_synthetic=num_synthetic,
        num_real=args.num_real,
        num_epochs=args.epochs
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
