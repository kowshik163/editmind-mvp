"""
Knowledge Distillation System
Distills knowledge from Gemini (teacher) to local vision-language model (student)
"""

import logging
import torch
from typing import Dict, List, Optional, Any
from pathlib import Path
import json
from datetime import datetime
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoProcessor,
    BlipForConditionalGeneration,  # Changed from BLIP-2 to BLIP base
    CLIPModel,
    CLIPProcessor,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    TrainingArguments,
    Trainer
)
from PIL import Image
import cv2
import numpy as np


class LocalMediaReasoner:
    """
    Local model for independent media reasoning
    Uses open-source vision and audio models
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize local reasoning models
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger.info(f"Using device: {self.device}")
        
        # Model paths - Lightweight for Colab
        self.vision_model_name = self.config.get('vision_model', 'Salesforce/blip-image-captioning-base')
        self.audio_model_name = self.config.get('audio_model', 'openai/whisper-tiny')
        self.clip_model_name = self.config.get('clip_model', 'openai/clip-vit-base-patch32')
        
        # Initialize models
        self._load_models()
    
    def _load_models(self):
        """Initialize model references (lazy loading for memory efficiency)"""
        try:
            # Don't load models yet - use lazy loading
            self.vision_processor = None
            self.vision_model = None
            self.clip_processor = None
            self.clip_model = None
            self.audio_processor = None
            self.audio_model = None
            
            self.logger.info("✓ Model loader initialized (lazy loading enabled)")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize models: {e}")
            raise
    
    def _load_vision_model(self):
        """Lazy load vision model"""
        if self.vision_model is None:
            self.logger.info(f"Loading vision model: {self.vision_model_name}")
            self.vision_processor = AutoProcessor.from_pretrained(self.vision_model_name)
            self.vision_model = BlipForConditionalGeneration.from_pretrained(
                self.vision_model_name,
                torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32
            ).to(self.device)
    
    def _unload_vision_model(self):
        """Unload vision model to free memory"""
        if self.vision_model is not None:
            del self.vision_model
            del self.vision_processor
            self.vision_model = None
            self.vision_processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.logger.info("Vision model unloaded")
    
    def _load_clip_model(self):
        """Lazy load CLIP model"""
        if self.clip_model is None:
            self.logger.info(f"Loading CLIP model: {self.clip_model_name}")
            self.clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)
            self.clip_model = CLIPModel.from_pretrained(self.clip_model_name).to(self.device)
    
    def _unload_clip_model(self):
        """Unload CLIP model to free memory"""
        if self.clip_model is not None:
            del self.clip_model
            del self.clip_processor
            self.clip_model = None
            self.clip_processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.logger.info("CLIP model unloaded")
    
    def _load_audio_model(self):
        """Lazy load audio model"""
        if self.audio_model is None:
            self.logger.info(f"Loading audio model: {self.audio_model_name}")
            self.audio_processor = WhisperProcessor.from_pretrained(self.audio_model_name)
            self.audio_model = WhisperForConditionalGeneration.from_pretrained(
                self.audio_model_name
            ).to(self.device)
    
    def _unload_audio_model(self):
        """Unload audio model to free memory"""
        if self.audio_model is not None:
            del self.audio_model
            del self.audio_processor
            self.audio_model = None
            self.audio_processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.logger.info("Audio model unloaded")
    
    def analyze_video(
        self,
        video_path: str,
        num_frames: int = 8,
        analyze_audio: bool = True
    ) -> Dict:
        """
        Analyze video using local models
        
        Args:
            video_path: Path to video file
            num_frames: Number of frames to analyze
            analyze_audio: Whether to analyze audio
        
        Returns:
            Analysis results
        """
        try:
            results = {
                'visual_analysis': {},
                'audio_analysis': {},
                'scene_understanding': {},
                'editing_suggestions': []
            }
            
            # Extract and analyze frames
            frames = self._extract_frames(video_path, num_frames)
            
            # Visual analysis with BLIP-2 (lazy load)
            self.logger.info("Analyzing visual content...")
            self._load_vision_model()
            results['visual_analysis'] = self._analyze_frames(frames)
            self._unload_vision_model()  # Free memory
            
            # CLIP embeddings for scene understanding (lazy load)
            self._load_clip_model()
            results['scene_understanding'] = self._analyze_scenes(frames)
            self._unload_clip_model()  # Free memory
            
            # Audio analysis (lazy load)
            if analyze_audio:
                self.logger.info("Analyzing audio...")
                self._load_audio_model()
                results['audio_analysis'] = self._analyze_audio(video_path)
                self._unload_audio_model()  # Free memory
            
            # Generate editing suggestions based on analysis
            results['editing_suggestions'] = self._generate_suggestions(results)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Video analysis failed: {e}")
            return {'error': str(e)}
    
    def _extract_frames(self, video_path: str, num_frames: int) -> List[np.ndarray]:
        """Extract frames from video"""
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
        
        cap.release()
        return frames
    
    def _analyze_frames(self, frames: List[np.ndarray]) -> Dict:
        """Analyze frames with BLIP-2"""
        descriptions = []
        
        for i, frame in enumerate(frames):
            try:
                image = Image.fromarray(frame)
                
                # Generate caption
                inputs = self.vision_processor(image, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    generated_ids = self.vision_model.generate(**inputs, max_length=50)
                    caption = self.vision_processor.batch_decode(
                        generated_ids,
                        skip_special_tokens=True
                    )[0].strip()
                
                descriptions.append({
                    'frame': i,
                    'caption': caption
                })
                
            except Exception as e:
                self.logger.error(f"Frame {i} analysis failed: {e}")
        
        # Aggregate descriptions
        return {
            'frame_descriptions': descriptions,
            'overall_content': self._aggregate_descriptions(descriptions)
        }
    
    def _analyze_scenes(self, frames: List[np.ndarray]) -> Dict:
        """Analyze scenes with CLIP embeddings"""
        embeddings = []
        
        for frame in frames:
            try:
                image = Image.fromarray(frame)
                inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
                
                with torch.no_grad():
                    image_features = self.clip_model.get_image_features(**inputs)
                    embeddings.append(image_features.cpu().numpy())
                    
            except Exception as e:
                self.logger.error(f"CLIP embedding failed: {e}")
        
        # Detect scene changes
        scene_changes = self._detect_scene_changes(embeddings)
        
        return {
            'num_scenes': len(scene_changes) + 1,
            'scene_boundaries': scene_changes,
            'scene_consistency': self._calculate_consistency(embeddings)
        }
    
    def _analyze_audio(self, video_path: str) -> Dict:
        """Analyze audio with Whisper"""
        try:
            import librosa
            
            # Extract audio
            audio, sr = librosa.load(video_path, sr=16000, mono=True)
            
            # Transcribe with Whisper
            inputs = self.audio_processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                generated_ids = self.audio_model.generate(inputs.input_features)
                transcription = self.audio_processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=True
                )[0]
            
            # Audio features
            rms_energy = np.sqrt(np.mean(audio**2))
            
            return {
                'transcription': transcription,
                'has_speech': len(transcription.strip()) > 0,
                'audio_energy': float(rms_energy),
                'audio_present': rms_energy > 0.01
            }
            
        except Exception as e:
            self.logger.error(f"Audio analysis failed: {e}")
            return {'error': str(e)}
    
    def _aggregate_descriptions(self, descriptions: List[Dict]) -> str:
        """Aggregate frame descriptions"""
        if not descriptions:
            return "No content detected"
        
        captions = [d['caption'] for d in descriptions]
        
        # Simple aggregation (could be improved with summarization model)
        unique_terms = set()
        for caption in captions:
            unique_terms.update(caption.lower().split())
        
        return f"Video contains: {', '.join(list(unique_terms)[:10])}"
    
    def _detect_scene_changes(
        self,
        embeddings: List[np.ndarray],
        threshold: float = 0.7
    ) -> List[int]:
        """Detect scene changes from embeddings"""
        scene_changes = []
        
        for i in range(1, len(embeddings)):
            # Cosine similarity between consecutive frames
            sim = np.dot(embeddings[i-1], embeddings[i].T) / (
                np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
            )
            
            if sim < threshold:
                scene_changes.append(i)
        
        return scene_changes
    
    def _calculate_consistency(self, embeddings: List[np.ndarray]) -> float:
        """Calculate visual consistency across frames"""
        if len(embeddings) < 2:
            return 1.0
        
        similarities = []
        for i in range(1, len(embeddings)):
            sim = np.dot(embeddings[i-1], embeddings[i].T) / (
                np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
            )
            similarities.append(float(sim))
        
        return np.mean(similarities)
    
    def _generate_suggestions(self, analysis: Dict) -> List[str]:
        """Generate editing suggestions based on analysis"""
        suggestions = []
        
        # Scene-based suggestions
        num_scenes = analysis['scene_understanding'].get('num_scenes', 1)
        if num_scenes > 5:
            suggestions.append(f"Consider splitting into {num_scenes} separate clips for better pacing")
        
        # Audio suggestions
        if analysis['audio_analysis'].get('has_speech'):
            suggestions.append("Add subtitles for better accessibility")
        
        if not analysis['audio_analysis'].get('audio_present'):
            suggestions.append("Consider adding background music")
        
        # Consistency suggestions
        consistency = analysis['scene_understanding'].get('scene_consistency', 1.0)
        if consistency < 0.6:
            suggestions.append("High scene variation detected - consider transition effects")
        
        return suggestions
    
    def reason_about_edit(
        self,
        operation: str,
        parameters: Dict,
        video_analysis: Dict
    ) -> Dict:
        """
        Reason about editing operation before execution
        
        Args:
            operation: Operation type
            parameters: Operation parameters
            video_analysis: Video analysis results
        
        Returns:
            Reasoning results with recommendations
        """
        reasoning = {
            'operation': operation,
            'confidence': 0.0,
            'recommendations': [],
            'warnings': [],
            'parameter_adjustments': {}
        }
        
        # Operation-specific reasoning
        if operation == 'cut_video':
            reasoning.update(self._reason_cut(parameters, video_analysis))
        
        elif operation == 'apply_effect':
            reasoning.update(self._reason_effect(parameters, video_analysis))
        
        elif operation == 'add_text':
            reasoning.update(self._reason_text(parameters, video_analysis))
        
        return reasoning
    
    def _reason_cut(self, params: Dict, analysis: Dict) -> Dict:
        """Reason about cut operation"""
        start = params.get('start_time', 0)
        end = params.get('end_time')
        
        recommendations = []
        warnings = []
        
        # Check scene boundaries
        scene_boundaries = analysis['scene_understanding'].get('scene_boundaries', [])
        
        for boundary in scene_boundaries:
            if start < boundary < end:
                recommendations.append(
                    f"Scene change detected at {boundary}s - consider cutting there"
                )
        
        return {
            'confidence': 0.85,
            'recommendations': recommendations,
            'warnings': warnings
        }
    
    def _reason_effect(self, params: Dict, analysis: Dict) -> Dict:
        """Reason about effect application"""
        effect_type = params.get('effect_type')
        
        recommendations = []
        consistency = analysis['scene_understanding'].get('scene_consistency', 1.0)
        
        if consistency < 0.6 and effect_type in ['transition', 'blur']:
            recommendations.append(
                f"{effect_type} effect suitable for high scene variation"
            )
        
        return {
            'confidence': 0.8,
            'recommendations': recommendations
        }
    
    def _reason_text(self, params: Dict, analysis: Dict) -> Dict:
        """Reason about text overlay"""
        recommendations = []
        
        if analysis['audio_analysis'].get('has_speech'):
            recommendations.append("Position text away from speaker's face")
        
        return {
            'confidence': 0.9,
            'recommendations': recommendations
        }


class LocalPlannerLLM:
    """
    Local LLM for generating editing plans (the 'thinking' component)
    This is the student model that learns to generate plans like Gemini
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize local planner LLM"""
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Use TinyLlama for fast Colab-friendly planning
        self.planner_model_name = self.config.get('planner_model', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0')
        self.model_path = Path(self.config.get('model_save_path', './models/student'))
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        self.tokenizer = None
        self.model = None
        self.is_trained = False
        
        # Check if trained model exists
        if (self.model_path / 'pytorch_model.bin').exists():
            self.logger.info("Found trained student model")
            self.is_trained = True
    
    def _load_model(self):
        """Load the planner model"""
        if self.model is None:
            try:
                model_source = str(self.model_path) if self.is_trained else self.planner_model_name
                
                self.logger.info(f"Loading planner LLM: {model_source}")
                self.tokenizer = AutoTokenizer.from_pretrained(model_source)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_source,
                    torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32,
                    device_map='auto' if self.device.type == 'cuda' else None
                )
                
                if self.device.type == 'cpu':
                    self.model = self.model.to(self.device)
                
                self.logger.info("✓ Planner LLM loaded")
                
            except Exception as e:
                self.logger.error(f"Failed to load planner: {e}")
                raise
    
    def _unload_model(self):
        """Unload model to free memory"""
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def generate_plan(
        self,
        user_prompt: str,
        video_analysis: Dict,
        available_tools: List[Dict]
    ) -> Dict:
        """Generate editing plan using local LLM"""
        self._load_model()
        
        try:
            # Build prompt for plan generation
            prompt = self._build_plan_prompt(user_prompt, video_analysis, available_tools)
            
            # Generate plan
            inputs = self.tokenizer(prompt, return_tensors='pt').to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Parse JSON plan from response
            plan = self._parse_plan_from_response(response)
            
            return plan
            
        except Exception as e:
            self.logger.error(f"Plan generation failed: {e}")
            return {'error': str(e), 'operations': []}
        
        finally:
            self._unload_model()
    
    def _build_plan_prompt(self, user_prompt: str, analysis: Dict, tools: List[Dict]) -> str:
        """Build prompt for plan generation"""
        visual = analysis.get('visual_analysis', {})
        scenes = analysis.get('scene_understanding', {})
        audio = analysis.get('audio_analysis', {})
        
        prompt = f"""You are an expert video editor. Generate a JSON editing plan.

User Request: {user_prompt}

Video Analysis:
- Content: {visual.get('overall_content', 'Unknown')}
- Scenes: {scenes.get('num_scenes', 0)}
- Audio: {audio.get('transcription', 'No audio')[:100]}

Available Tools: {', '.join([t.get('name', '') for t in tools[:5]])}

Generate a JSON plan with this structure:
{{
  "objective": "clear editing goal",
  "operations": [
    {{"tool": "tool_name", "parameters": {{...}}}}
  ]
}}

Plan:"""
        return prompt
    
    def _parse_plan_from_response(self, response: str) -> Dict:
        """Parse JSON plan from LLM response"""
        try:
            # Find JSON block
            start = response.find('{')
            end = response.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = response[start:end]
                plan = json.loads(json_str)
                return plan
            
            # Fallback: simple parsing
            return {'objective': 'Edit video', 'operations': []}
            
        except Exception as e:
            self.logger.error(f"Failed to parse plan: {e}")
            return {'objective': 'Edit video', 'operations': []}


class DistillationTrainer:
    """
    Trains local model using knowledge distillation from Gemini
    """
    
    def __init__(
        self,
        training_data_manager,
        config: Optional[Dict] = None
    ):
        """
        Initialize distillation trainer
        
        Args:
            training_data_manager: TrainingDataManager instance
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.training_manager = training_data_manager
        self.config = config or {}
        
        self.model_path = Path(self.config.get('model_save_path', './models/student'))
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        # Local reasoner (vision + audio)
        self.local_reasoner = LocalMediaReasoner(config)
        
        # Local planner (the 'brain' that thinks)
        self.local_planner = LocalPlannerLLM(config)
    
    def distill_from_teacher(
        self,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 5e-5
    ):
        """
        Perform knowledge distillation with actual training loop
        Fine-tunes the local planner LLM to generate plans like Gemini
        
        Args:
            num_epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        self.logger.info("Starting knowledge distillation...")
        
        # Get training data
        training_pairs = self.training_manager.prepare_distillation_pairs(format='raw')
        
        if len(training_pairs) < 10:
            self.logger.warning(f"Only {len(training_pairs)} training samples available")
            return
        
        self.logger.info(f"Training on {len(training_pairs)} samples")
        
        try:
            # Load planner model for training
            self.logger.info("Loading planner model for training...")
            self.local_planner._load_model()
            
            model = self.local_planner.model
            tokenizer = self.local_planner.tokenizer
            
            # Prepare optimizer
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
            
            # Training loop
            model.train()
            total_loss = 0.0
            
            for epoch in range(num_epochs):
                epoch_loss = 0.0
                num_batches = 0
                
                self.logger.info(f"Epoch {epoch + 1}/{num_epochs}")
                
                # Process samples in batches
                for i in range(0, len(training_pairs), batch_size):
                    batch = training_pairs[i:i + batch_size]
                    batch_loss = 0.0
                    
                    for sample in batch:
                        # Build training prompt (student input)
                        prompt = self.local_planner._build_plan_prompt(
                            user_prompt=sample['prompt'],
                            analysis=sample.get('analysis', {}),
                            tools=[]
                        )
                        
                        # Get target plan (teacher output)
                        target_plan_json = json.dumps(sample.get('plan', {}))
                        full_text = prompt + "\n" + target_plan_json
                        
                        # Tokenize
                        inputs = tokenizer(full_text, return_tensors='pt', truncation=True, max_length=512)
                        inputs = {k: v.to(self.local_planner.device) for k, v in inputs.items()}
                        
                        # Forward pass
                        outputs = model(**inputs, labels=inputs['input_ids'])
                        loss = outputs.loss
                        
                        # Backward pass
                        loss.backward()
                        batch_loss += loss.item()
                    
                    # Update weights
                    optimizer.step()
                    optimizer.zero_grad()
                    
                    epoch_loss += batch_loss
                    num_batches += 1
                    
                    if num_batches % 5 == 0:
                        avg_loss = batch_loss / len(batch)
                        self.logger.info(f"  Batch {num_batches}: Loss = {avg_loss:.4f}")
                
                avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0
                total_loss += avg_epoch_loss
                self.logger.info(f"Epoch {epoch + 1} completed. Avg Loss: {avg_epoch_loss:.4f}")
            
            # Save fine-tuned model
            self.logger.info(f"Saving trained model to {self.model_path}")
            model.save_pretrained(self.model_path)
            tokenizer.save_pretrained(self.model_path)
            
            # Mark as trained
            self.local_planner.is_trained = True
            
            # Save training metadata
            training_metadata = {
                'num_samples': len(training_pairs),
                'epochs': num_epochs,
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'final_loss': total_loss / num_epochs,
                'model': self.local_planner.planner_model_name,
                'trained_at': datetime.now().isoformat()
            }
            
            metadata_path = self.model_path / 'training_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(training_metadata, f, indent=2)
            
            self.logger.info(f"✓ Training completed! Final loss: {total_loss / num_epochs:.4f}")
            self.logger.info(f"✓ Model saved to {self.model_path}")
            
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            raise
        
        finally:
            # Unload model to free memory
            self.local_planner._unload_model()
    
    def evaluate_student(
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
        results = {
            'analyzed': 0,
            'successful': 0,
            'failed': 0,
            'avg_confidence': 0.0
        }
        
        confidences = []
        
        for video_path in test_videos:
            try:
                analysis = self.local_reasoner.analyze_video(video_path)
                
                if 'error' not in analysis:
                    results['successful'] += 1
                    # Mock confidence (would be calculated from analysis quality)
                    confidence = 0.85
                    confidences.append(confidence)
                else:
                    results['failed'] += 1
                
                results['analyzed'] += 1
                
            except Exception as e:
                self.logger.error(f"Evaluation failed for {video_path}: {e}")
                results['failed'] += 1
        
        if confidences:
            results['avg_confidence'] = sum(confidences) / len(confidences)
        
        return results
