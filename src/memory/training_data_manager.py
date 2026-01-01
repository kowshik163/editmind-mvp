"""
Training Data Manager
Collects, stores, and manages training data for knowledge distillation
"""

import json
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import hashlib


class TrainingDataManager:
    """
    Manages training data collection from successful edits
    Prepares data for knowledge distillation from Gemini to local model
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize training data manager
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        self.data_path = Path(self.config.get('data_path', './data/training'))
        self.min_confidence = self.config.get('min_confidence_to_save', 0.8)
        self.save_enabled = self.config.get('save_successful_edits', True)
        
        # Create directories
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.samples_dir = self.data_path / 'samples'
        self.samples_dir.mkdir(exist_ok=True)
        
        # Metadata file
        self.metadata_file = self.data_path / 'training_metadata.json'
        self.metadata = self._load_metadata()
        
        self.logger.info(f"TrainingDataManager initialized: {len(self.metadata)} samples")
    
    def _load_metadata(self) -> Dict:
        """Load training metadata"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.error(f"Failed to load metadata: {e}")
        return {'samples': [], 'stats': {'total': 0, 'by_type': {}}}
    
    def _save_metadata(self):
        """Save training metadata"""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save metadata: {e}")
    
    def add_training_sample(
        self,
        user_prompt: str,
        media_info: List[Dict],
        gemini_analysis: Dict,
        gemini_plan: Dict,
        execution_result: Dict,
        confidence: float
    ) -> bool:
        """
        Add a training sample from successful edit
        
        Args:
            user_prompt: User's original request
            media_info: Information about media files
            gemini_analysis: Gemini's analysis output
            gemini_plan: Gemini's editing plan
            execution_result: Execution results
            confidence: Confidence score of the edit
        
        Returns:
            True if sample was saved
        """
        if not self.save_enabled:
            return False
        
        if confidence < self.min_confidence:
            self.logger.debug(f"Skipping sample (confidence {confidence} < {self.min_confidence})")
            return False
        
        try:
            # Generate unique ID
            sample_id = hashlib.md5(
                f"{user_prompt}{datetime.now().isoformat()}".encode()
            ).hexdigest()[:12]
            
            # Create training sample
            sample = {
                'id': sample_id,
                'timestamp': datetime.now().isoformat(),
                'user_prompt': user_prompt,
                'media_info': media_info,
                'input': {
                    'prompt': user_prompt,
                    'media_types': [m.get('type') for m in media_info],
                    'num_files': len(media_info)
                },
                'teacher_output': {
                    'analysis': gemini_analysis,
                    'plan': gemini_plan,
                    'custom_code': gemini_plan.get('custom_code', {})
                },
                'execution': {
                    'success': execution_result.get('success'),
                    'operations': execution_result.get('operations_completed', []),
                    'output_path': execution_result.get('final_output'),
                    'live_understanding': execution_result.get('editing_summary', {})
                },
                'visual_learning': {
                    'comparative_analysis': gemini_plan.get('comparative_learning', {}),
                    'live_monitoring': execution_result.get('editing_summary', {}),
                    'operations_visual_feedback': [
                        {
                            'tool': op.get('tool'),
                            'before': op.get('live_before', {}),
                            'after': op.get('live_after', {}),
                            'visual_changes': op.get('live_after', {}).get('changes_detected', [])
                        }
                        for op in gemini_plan.get('operations', [])
                        if op.get('live_before') or op.get('live_after')
                    ]
                },
                'confidence': confidence,
                'intent_type': self._classify_intent(user_prompt)
            }
            
            # Save sample file
            sample_file = self.samples_dir / f"{sample_id}.json"
            with open(sample_file, 'w') as f:
                json.dump(sample, f, indent=2)
            
            # Update metadata
            self.metadata['samples'].append({
                'id': sample_id,
                'timestamp': sample['timestamp'],
                'intent_type': sample['intent_type'],
                'confidence': confidence
            })
            self.metadata['stats']['total'] += 1
            
            intent_type = sample['intent_type']
            if intent_type not in self.metadata['stats']['by_type']:
                self.metadata['stats']['by_type'][intent_type] = 0
            self.metadata['stats']['by_type'][intent_type] += 1
            
            self._save_metadata()
            
            self.logger.info(f"✓ Training sample saved: {sample_id} ({intent_type})")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save training sample: {e}")
            return False
    
    def _classify_intent(self, prompt: str) -> str:
        """Classify intent type for categorization"""
        prompt_lower = prompt.lower()
        
        if any(w in prompt_lower for w in ['cut', 'trim', 'clip']):
            return 'cutting'
        elif any(w in prompt_lower for w in ['merge', 'concat', 'combine']):
            return 'merging'
        elif any(w in prompt_lower for w in ['effect', 'filter', 'style']):
            return 'effects'
        elif any(w in prompt_lower for w in ['audio', 'music', 'sound']):
            return 'audio'
        elif any(w in prompt_lower for w in ['text', 'title', 'caption']):
            return 'text'
        else:
            return 'complex'
    
    def get_training_dataset(
        self,
        intent_type: Optional[str] = None,
        min_confidence: Optional[float] = None,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """
        Get training dataset with optional filters
        
        Args:
            intent_type: Filter by intent type
            min_confidence: Minimum confidence threshold
            limit: Maximum number of samples
        
        Returns:
            List of training samples
        """
        samples = []
        
        for sample_meta in self.metadata['samples']:
            # Apply filters
            if intent_type and sample_meta.get('intent_type') != intent_type:
                continue
            
            if min_confidence and sample_meta.get('confidence', 0) < min_confidence:
                continue
            
            # Load sample
            sample_file = self.samples_dir / f"{sample_meta['id']}.json"
            if sample_file.exists():
                try:
                    with open(sample_file, 'r') as f:
                        sample = json.load(f)
                        samples.append(sample)
                except Exception as e:
                    self.logger.error(f"Failed to load sample {sample_meta['id']}: {e}")
            
            if limit and len(samples) >= limit:
                break
        
        return samples
    
    def prepare_distillation_pairs(
        self,
        format: str = 'llama'
    ) -> List[Dict]:
        """
        Prepare training data in format for distillation
        
        Args:
            format: Output format ('llama', 'alpaca', 'raw')
        
        Returns:
            List of training pairs
        """
        samples = self.get_training_dataset()
        pairs = []
        
        for sample in samples:
            if format == 'llama':
                # LLaMA instruction format
                pair = {
                    'instruction': self._build_instruction(sample),
                    'input': sample['user_prompt'],
                    'output': self._build_output(sample)
                }
            elif format == 'alpaca':
                # Alpaca format
                pair = {
                    'instruction': "Analyze media and generate editing plan",
                    'input': f"User request: {sample['user_prompt']}\nMedia: {sample['input']['num_files']} files",
                    'output': json.dumps(sample['teacher_output']['plan'])
                }
            else:
                # Raw format
                pair = {
                    'prompt': sample['user_prompt'],
                    'media_info': sample['media_info'],
                    'analysis': sample['teacher_output']['analysis'],
                    'plan': sample['teacher_output']['plan']
                }
            
            pairs.append(pair)
        
        return pairs
    
    def _build_instruction(self, sample: Dict) -> str:
        """Build instruction for training"""
        return f"""You are an AI video editor. Analyze the provided media and user request, then generate a detailed editing plan.

Media files: {sample['input']['num_files']} ({', '.join(sample['input']['media_types'])})
User request: {sample['user_prompt']}

Provide:
1. Detailed analysis of each media file
2. Step-by-step editing plan with tools and parameters
3. Any custom code needed for effects
"""
    
    def _build_output(self, sample: Dict) -> str:
        """Build expected output for training"""
        output = {
            'analysis': sample['teacher_output']['analysis'],
            'plan': sample['teacher_output']['plan']
        }
        return json.dumps(output, indent=2)
    
    def export_for_fine_tuning(
        self,
        output_file: str,
        format: str = 'jsonl'
    ):
        """
        Export training data for fine-tuning
        
        Args:
            output_file: Output file path
            format: Output format ('jsonl', 'json', 'csv')
        """
        pairs = self.prepare_distillation_pairs()
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'jsonl':
            with open(output_path, 'w') as f:
                for pair in pairs:
                    f.write(json.dumps(pair) + '\n')
        elif format == 'json':
            with open(output_path, 'w') as f:
                json.dump(pairs, f, indent=2)
        
        self.logger.info(f"Exported {len(pairs)} training pairs to {output_file}")
    
    def get_statistics(self) -> Dict:
        """Get training data statistics"""
        return {
            'total_samples': self.metadata['stats']['total'],
            'by_type': self.metadata['stats']['by_type'],
            'high_confidence': len([
                s for s in self.metadata['samples']
                if s.get('confidence', 0) >= 0.9
            ]),
            'recent_samples': len([
                s for s in self.metadata['samples']
                if datetime.fromisoformat(s['timestamp']) > datetime.now().replace(hour=0, minute=0)
            ])
        }
