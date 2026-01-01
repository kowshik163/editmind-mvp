"""
Training Orchestrator
Manages the complete training lifecycle for knowledge distillation
"""

import logging
from typing import Dict, List, Optional
from pathlib import Path
import schedule
import time

from .training_data_manager import TrainingDataManager
from .distillation import DistillationTrainer, LocalMediaReasoner


class TrainingOrchestrator:
    """
    Orchestrates training and distillation process
    Manages when to use teacher (Gemini) vs student (local model)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize training orchestrator
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        # Initialize components
        self.data_manager = TrainingDataManager(config)
        self.trainer = DistillationTrainer(self.data_manager, config)
        self.local_reasoner = self.trainer.local_reasoner
        
        # Training settings
        self.auto_train = self.config.get('auto_train', True)
        self.train_interval = self.config.get('train_interval_hours', 24)
        self.min_samples_for_training = self.config.get('min_samples', 20)
        
        # Model usage strategy
        self.student_confidence_threshold = self.config.get('student_confidence_threshold', 0.7)
        self.always_use_teacher = self.config.get('always_use_teacher', False)
        self.use_student_for_analysis = self.config.get('use_student_for_analysis', True)
        
        self.logger.info("TrainingOrchestrator initialized")
    
    def should_use_student(self, task_complexity: str = 'medium') -> bool:
        """
        Decide whether to use student model or teacher
        
        Args:
            task_complexity: Task complexity ('simple', 'medium', 'complex')
        
        Returns:
            True if student should be used
        """
        if self.always_use_teacher:
            return False
        
        # Check if student is ready
        stats = self.data_manager.get_statistics()
        if stats['total_samples'] < 10:
            self.logger.info("Student model not ready (insufficient training data)")
            return False
        
        # Use student for simple/medium tasks
        if task_complexity in ['simple', 'medium'] and self.use_student_for_analysis:
            return True
        
        return False
    
    def analyze_with_student(
        self,
        video_path: str,
        user_prompt: str
    ) -> Dict:
        """
        Analyze video using student model
        
        Args:
            video_path: Path to video
            user_prompt: User's request
        
        Returns:
            Analysis results with confidence
        """
        self.logger.info("Analyzing with student model...")
        
        try:
            # Local analysis
            analysis = self.local_reasoner.analyze_video(video_path)
            
            # Calculate confidence based on analysis quality
            confidence = self._calculate_confidence(analysis)
            
            return {
                'analysis': analysis,
                'confidence': confidence,
                'source': 'student',
                'should_escalate': confidence < self.student_confidence_threshold
            }
            
        except Exception as e:
            self.logger.error(f"Student analysis failed: {e}")
            return {
                'error': str(e),
                'confidence': 0.0,
                'source': 'student',
                'should_escalate': True
            }
    
    def _calculate_confidence(self, analysis: Dict) -> float:
        """Calculate confidence score from analysis"""
        confidence = 1.0
        
        # Reduce confidence if errors
        if 'error' in analysis:
            confidence *= 0.1
        
        # Check analysis completeness
        if not analysis.get('visual_analysis'):
            confidence *= 0.7
        
        if not analysis.get('scene_understanding'):
            confidence *= 0.8
        
        return confidence
    
    def record_successful_edit(
        self,
        user_prompt: str,
        media_info: List[Dict],
        gemini_analysis: Dict,
        gemini_plan: Dict,
        execution_result: Dict,
        confidence: float = 0.9
    ):
        """
        Record successful edit for training
        
        Args:
            user_prompt: User's request
            media_info: Media file information
            gemini_analysis: Gemini's analysis
            gemini_plan: Gemini's plan
            execution_result: Execution results
            confidence: Confidence score
        """
        success = self.data_manager.add_training_sample(
            user_prompt=user_prompt,
            media_info=media_info,
            gemini_analysis=gemini_analysis,
            gemini_plan=gemini_plan,
            execution_result=execution_result,
            confidence=confidence
        )
        
        if success:
            self.logger.info("✓ Training sample recorded")
            
            # Check if we should trigger training
            if self.auto_train:
                self._check_and_train()
    
    def _check_and_train(self):
        """Check if training should be triggered"""
        stats = self.data_manager.get_statistics()
        
        if stats['total_samples'] >= self.min_samples_for_training:
            # Check recent samples
            if stats['recent_samples'] >= 5:
                self.logger.info("Triggering automatic training...")
                self.train_student()
    
    def train_student(
        self,
        num_epochs: int = 3,
        force: bool = False
    ):
        """
        Train student model
        
        Args:
            num_epochs: Number of training epochs
            force: Force training even with few samples
        """
        stats = self.data_manager.get_statistics()
        
        if not force and stats['total_samples'] < self.min_samples_for_training:
            self.logger.warning(
                f"Insufficient training data: {stats['total_samples']} < {self.min_samples_for_training}"
            )
            return
        
        self.logger.info(f"Training student model on {stats['total_samples']} samples...")
        
        try:
            self.trainer.distill_from_teacher(num_epochs=num_epochs)
            self.logger.info("✓ Student model training completed")
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
    
    def evaluate_student_performance(
        self,
        test_videos: List[str]
    ) -> Dict:
        """
        Evaluate student model performance
        
        Args:
            test_videos: List of test video paths
        
        Returns:
            Evaluation metrics
        """
        self.logger.info(f"Evaluating student model on {len(test_videos)} videos...")
        
        results = self.trainer.evaluate_student(test_videos)
        
        self.logger.info(f"""
Student Model Evaluation:
- Analyzed: {results['analyzed']}
- Successful: {results['successful']}
- Failed: {results['failed']}
- Average Confidence: {results['avg_confidence']:.2f}
        """)
        
        return results
    
    def get_training_progress(self) -> Dict:
        """Get current training progress"""
        stats = self.data_manager.get_statistics()
        
        return {
            'total_samples': stats['total_samples'],
            'samples_by_type': stats['by_type'],
            'high_confidence_samples': stats['high_confidence'],
            'ready_for_training': stats['total_samples'] >= self.min_samples_for_training,
            'student_enabled': self.use_student_for_analysis,
            'min_samples_needed': self.min_samples_for_training
        }
    
    def schedule_periodic_training(self):
        """Schedule periodic training"""
        if not self.auto_train:
            return
        
        schedule.every(self.train_interval).hours.do(self.train_student)
        
        self.logger.info(f"Scheduled training every {self.train_interval} hours")
    
    def run_training_loop(self):
        """Run continuous training loop (for background process)"""
        self.schedule_periodic_training()
        
        while True:
            schedule.run_pending()
            time.sleep(3600)  # Check every hour
