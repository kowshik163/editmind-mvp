"""
Google Colab Training Script for EditMind MVP
Optimized for Colab's free tier with lightweight models

Run in Colab:
    !python train_colab.py
"""

import os
import sys
import yaml
import logging
from pathlib import Path
import torch

# Add project root to path
sys.path.insert(0, '/content/editmind_mvp')

from src.agent.main_agent import VideoEditingAgent
from src.memory.distillation import DistillationTrainer, LocalMediaReasoner
from src.memory.training_data_manager import TrainingDataManager
from scripts.generate_synthetic_data import SyntheticDataGenerator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ColabTrainingPipeline:
    """
    Simplified training pipeline for Google Colab
    - Uses lightweight models (BLIP base, TinyLlama, Whisper tiny)
    - Generates synthetic data only (no large downloads)
    - Optimized for T4 GPU with ~15GB VRAM
    """
    
    def __init__(self):
        """Initialize Colab training pipeline"""
        logger.info("🚀 Initializing Colab Training Pipeline...")
        
        # Colab-optimized configuration
        self.config = {
            'api_keys': {
                'gemini': os.getenv('GEMINI_API_KEY', '')
            },
            'models': {
                'vision_model': 'Salesforce/blip-image-captioning-base',
                'audio_model': 'openai/whisper-tiny',
                'clip_model': 'openai/clip-vit-base-patch32',
                'planner_model': 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'
            },
            'training': {
                'batch_size': 2,
                'epochs': 2,
                'learning_rate': 1e-4,
                'num_synthetic_videos': 30,
                'num_real_videos': 0  # Skip real videos for quick MVP
            },
            'paths': {
                'data_dir': '/content/editmind_mvp/data',
                'output_dir': '/content/editmind_mvp/models/student',
                'logs_dir': '/content/editmind_mvp/logs'
            }
        }
        
        # Setup directories
        self.setup_directories()
        
        # Check GPU
        self.check_gpu()
        
    def setup_directories(self):
        """Create necessary directories"""
        for dir_path in self.config['paths'].values():
            Path(dir_path).mkdir(parents=True, exist_ok=True)
        logger.info("✓ Directories created")
    
    def check_gpu(self):
        """Check GPU availability"""
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            logger.info(f"✓ GPU detected: {gpu_name} ({gpu_memory:.1f}GB)")
        else:
            logger.warning("⚠ No GPU detected! Training will be slow on CPU")
    
    def generate_synthetic_data(self):
        """Generate synthetic training videos"""
        logger.info("\n📹 Generating Synthetic Training Data...")
        
        output_dir = Path(self.config['paths']['data_dir']) / 'synthetic'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        generator = SyntheticDataGenerator(output_dir=str(output_dir))
        
        num_videos = self.config['training']['num_synthetic_videos']
        video_paths = generator.generate_dataset(num_samples=num_videos)
        
        logger.info(f"✓ Generated {len(video_paths)} synthetic videos")
        return video_paths
    
    def collect_training_data(self, video_paths):
        """Collect training data from Gemini teacher"""
        logger.info("\n🎓 Collecting Training Data from Gemini...")
        
        if not self.config['api_keys']['gemini']:
            logger.error("❌ GEMINI_API_KEY not set!")
            logger.info("Set it in Colab: import os; os.environ['GEMINI_API_KEY'] = 'your_key'")
            return []
        
        # Initialize agent
        agent = VideoEditingAgent(self.config)
        training_data = []
        
        # Process each video
        for i, video_path in enumerate(video_paths[:10], 1):  # Limit to 10 for quick MVP
            logger.info(f"\nProcessing video {i}/10: {Path(video_path).name}")
            
            try:
                # Simple editing prompt
                prompt = "Add text 'Hello World' at center for 2 seconds"
                
                # Get Gemini's analysis and plan
                result = agent.process_request(video_path, prompt)
                
                if 'plan' in result:
                    training_data.append({
                        'video_path': video_path,
                        'prompt': prompt,
                        'teacher_plan': result['plan'],
                        'teacher_analysis': result.get('analysis', {}),
                        'student_analysis': result.get('student_analysis', {}),
                        'comparative_learning': result.get('comparative_learning', {})
                    })
                    logger.info(f"✓ Collected training sample {i}")
                    
            except Exception as e:
                logger.error(f"Failed to process {video_path}: {e}")
                continue
        
        logger.info(f"\n✓ Collected {len(training_data)} training samples")
        return training_data
    
    def train_student_model(self, training_data):
        """Train student model via knowledge distillation"""
        logger.info("\n🧠 Training Student Model...")
        
        if not training_data:
            logger.error("❌ No training data available!")
            return False
        
        try:
            # Initialize trainer
            trainer = DistillationTrainer(self.config)
            
            # Train
            logger.info(f"Training with {len(training_data)} samples...")
            trainer.distill_from_teacher(
                training_data,
                epochs=self.config['training']['epochs'],
                batch_size=self.config['training']['batch_size']
            )
            
            logger.info("✓ Training completed!")
            return True
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def evaluate_model(self):
        """Quick evaluation of trained model"""
        logger.info("\n📊 Evaluating Model...")
        
        try:
            # Generate test video
            test_dir = Path(self.config['paths']['data_dir']) / 'test'
            test_dir.mkdir(exist_ok=True)
            
            generator = SyntheticDataGenerator(output_dir=str(test_dir))
            test_video = generator.generate_text_overlay_example(0)
            
            # Test student model
            reasoner = LocalMediaReasoner(self.config)
            result = reasoner.analyze_video(test_video)
            
            logger.info("✓ Model evaluation completed")
            logger.info(f"Visual analysis: {result.get('visual_analysis', {})}")
            
            return True
            
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return False
    
    def run_complete_training(self):
        """Run the complete training pipeline"""
        logger.info("\n" + "="*60)
        logger.info("🎬 EDITMIND MVP - COLAB TRAINING")
        logger.info("="*60)
        
        try:
            # Step 1: Generate synthetic data
            video_paths = self.generate_synthetic_data()
            if not video_paths:
                logger.error("❌ Failed to generate synthetic data")
                return False
            
            # Step 2: Collect training data from Gemini
            training_data = self.collect_training_data(video_paths)
            if not training_data:
                logger.error("❌ Failed to collect training data")
                return False
            
            # Step 3: Train student model
            success = self.train_student_model(training_data)
            if not success:
                logger.error("❌ Training failed")
                return False
            
            # Step 4: Evaluate model
            self.evaluate_model()
            
            logger.info("\n" + "="*60)
            logger.info("✅ TRAINING COMPLETED SUCCESSFULLY!")
            logger.info("="*60)
            logger.info(f"\nTrained model saved to: {self.config['paths']['output_dir']}")
            logger.info("You can now use the trained model for local video editing!")
            
            return True
            
        except Exception as e:
            logger.error(f"\n❌ Training pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point"""
    
    # Check for API key
    if not os.getenv('GEMINI_API_KEY'):
        print("\n⚠️  WARNING: GEMINI_API_KEY not set!")
        print("\nTo set it in Colab, run:")
        print("  import os")
        print("  os.environ['GEMINI_API_KEY'] = 'your_api_key_here'")
        print("\nThen run this script again.\n")
        return
    
    # Run training
    pipeline = ColabTrainingPipeline()
    pipeline.run_complete_training()


if __name__ == '__main__':
    main()
