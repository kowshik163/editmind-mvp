"""
Main Agent (The Student/Brain)
This is the core AI agent that orchestrates the video editing process.
It decides when to consult Gemini, which tools to use, and learns over time.
"""

import os
import logging
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import yaml


class MainAgent:
    """
    The Main AI Agent - Acts as the conductor/orchestrator.
    Handles user conversation, tool selection, and learns from Gemini over time.
    """
    
    def __init__(self, config_path: str = "./config/config.yaml"):
        """
        Initialize the Main Agent
        
        Args:
            config_path: Path to the main configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        self.model_config = self._load_config("./config/model_config.yaml")
        
        # State management
        self.conversation_history = []
        self.current_video = None
        self.current_plan = None
        self.execution_context = {}
        
        # Components (to be initialized)
        self.gemini_client = None
        self.memory_bank = None
        self.tool_selector = None
        self.executor = None
        
        # Learning metrics
        self.confidence_score = 0.0
        self.gemini_consultations = 0
        self.successful_edits = 0
        
        self.logger.info("MainAgent initialized")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            self.logger.error(f"Failed to load config from {config_path}: {e}")
            return {}
    
    def initialize_components(self):
        """
        Initialize all agent components (Gemini, Memory, Tools, Execution Engine, etc.)
        This is separated from __init__ for lazy loading
        """
        self.logger.info("Initializing agent components...")
        
        # Initialize Gemini client
        from src.gemini.api_client import GeminiClient
        self.gemini_client = GeminiClient(self.config['gemini'])
        
        # Initialize memory bank
        try:
            from src.memory.memory_bank import MemoryBank
            self.memory_bank = MemoryBank(self.config['memory'])
        except Exception as e:
            self.logger.warning(f"Memory bank initialization failed: {e}")
            self.memory_bank = None
        
        # Initialize tool selector
        from src.agent.tool_selector import ToolSelector
        self.tool_selector = ToolSelector(self.model_config['tools'])
        
        # Initialize training orchestrator
        try:
            from src.memory.training_orchestrator import TrainingOrchestrator
            self.training_orchestrator = TrainingOrchestrator(self.config.get('training', {}))
            self.logger.info("Training orchestrator initialized")
        except Exception as e:
            self.logger.warning(f"Training orchestrator initialization failed: {e}")
            self.training_orchestrator = None
        
        # Initialize execution engine with live monitoring
        from src.execution.execution_engine import ExecutionEngine
        local_reasoner = None
        if self.training_orchestrator and hasattr(self.training_orchestrator, 'trainer'):
            local_reasoner = self.training_orchestrator.trainer.local_reasoner
        
        self.executor = ExecutionEngine(
            config=self.config.get('video', {}),
            local_reasoner=local_reasoner
        )
        
        self.logger.info("All components initialized successfully")
    
    def process_request(self, user_prompt: str, media_paths: Optional[Union[str, List[str]]] = None) -> Dict[str, Any]:
        """
        Main entry point for processing user requests
        Supports multiple media files (video, audio, images)
        
        Args:
            user_prompt: User's natural language editing request
            media_paths: Single path or list of paths to media files
        
        Returns:
            Response dictionary with status, plan, and results
        """
        self.logger.info(f"Processing request: {user_prompt}")
        
        # Normalize media_paths to list
        if media_paths:
            if isinstance(media_paths, str):
                media_paths = [media_paths]
            self.current_video = media_paths
        
        # Validate media files if provided
        if media_paths:
            from src.utils.media_handler import MediaHandler
            media_handler = MediaHandler()
            
            try:
                valid_files, summary = media_handler.prepare_for_upload(media_paths)
                self.logger.info(
                    f"Media validation: {summary['valid_files']}/{summary['total_files']} files valid, "
                    f"{summary['total_size_mb']}MB total"
                )
                self.current_video = valid_files
                
                if summary['invalid_files'] > 0:
                    self.logger.warning(f"Skipped {summary['invalid_files']} invalid files")
                    
            except ValueError as e:
                return {
                    "success": False,
                    "error": str(e),
                    "message": "No valid media files to process"
                }
        
        # Update conversation history
        self.conversation_history.append({
            "role": "user",
            "content": user_prompt,
            "media": self.current_video
        })
        
        # PRE-EDIT ANALYSIS WITH STUDENT MODEL
        student_analysis = None
        if self.training_orchestrator and self.current_video:
            task_complexity = self._estimate_complexity(user_prompt)
            
            if self.training_orchestrator.should_use_student(task_complexity):
                # Analyze with local model BEFORE consulting Gemini
                self.logger.info("🔍 Pre-edit analysis with student model...")
                video_path = self.current_video[0] if isinstance(self.current_video, list) else self.current_video
                
                student_result = self.training_orchestrator.analyze_with_student(
                    video_path=video_path,
                    user_prompt=user_prompt
                )
                
                student_analysis = student_result.get('analysis')
                self.logger.info(
                    f"Student analysis confidence: {student_result.get('confidence', 0):.2f}"
                )
        
        # Step 1: Understand the request
        intent = self._analyze_intent(user_prompt)
        
        # Step 2: Decide if we need Gemini
        should_consult_gemini = self._should_consult_gemini(intent, user_prompt)
        
        # Step 3: Generate plan
        if should_consult_gemini:
            plan = self._consult_gemini_for_plan(user_prompt, student_pre_analysis=student_analysis)
            
            # COMPARATIVE LEARNING: Student analyzes and compares with Gemini
            if self.training_orchestrator and self.current_video:
                self.logger.info("🔍 Student analyzing independently to compare with Gemini...")
                
                video_path = self.current_video[0] if isinstance(self.current_video, list) else self.current_video
                
                # Student's independent analysis
                student_independent = self.training_orchestrator.analyze_with_student(
                    video_path=video_path,
                    user_prompt=user_prompt
                )
                
                # Compare student's analysis with Gemini's
                comparison = self._compare_analyses(
                    student_analysis=student_independent.get('analysis', {}),
                    gemini_analysis=plan.get('analysis', {}),
                    gemini_plan=plan
                )
                
                # Log learning insights
                if comparison.get('differences'):
                    self.logger.info("📚 Learning from Gemini:")
                    for diff in comparison['differences'][:3]:
                        self.logger.info(f"  - {diff}")
                
                # Store comparison for training
                plan['comparative_learning'] = comparison
                plan['student_independent_analysis'] = student_independent.get('analysis', {})
                
        else:
            plan = self._generate_plan_locally(user_prompt, intent)
        
        # Check if plan generation failed
        if plan.get('error'):
            return {
                "success": False,
                "error": plan['error'],
                "message": f"Failed to generate plan: {plan['error']}",
                "plan": plan
            }
        
        # DURING-EDIT REASONING WITH STUDENT MODEL
        if self.training_orchestrator:
            # Use student's own analysis if available, otherwise use pre-analysis
            analysis_for_reasoning = plan.get('student_independent_analysis', student_analysis)
            
            if analysis_for_reasoning:
                # Have student reason about operations before execution
                self.logger.info("🧠 Student reasoning about editing plan...")
                for operation in plan.get('operations', []):
                    reasoning = self.training_orchestrator.local_reasoner.reason_about_edit(
                        operation=operation.get('tool'),
                        parameters=operation.get('parameters', {}),
                        video_analysis=analysis_for_reasoning
                    )
                    
                    # Add student reasoning to operation
                    operation['student_reasoning'] = reasoning
                    
                    # Include Gemini's intent understanding
                    if plan.get('comparative_learning'):
                        operation['gemini_intent'] = self._extract_operation_intent(
                            operation, plan.get('analysis', {}), plan.get('comparative_learning', {})
                        )
                    
                    if reasoning.get('recommendations'):
                        self.logger.info(
                            f"Student recommendations for {operation['tool']}: "
                            f"{reasoning['recommendations']}"
                        )
        
        # Step 4: Execute plan
        result = self._execute_plan(plan)
        
        # POST-EDIT VALIDATION WITH STUDENT MODEL
        if self.training_orchestrator and result['success'] and result.get('final_output'):
            self.logger.info("✅ Post-edit validation with student model...")
            post_analysis = self.training_orchestrator.analyze_with_student(
                video_path=result['final_output'],
                user_prompt=f"Validate: {user_prompt}"
            )
            
            result['post_edit_analysis'] = post_analysis
        
        # Step 5: Learn from this interaction
        if result['success']:
            self._update_learning(user_prompt, plan, result, student_analysis)
        
        # Update conversation history
        self.conversation_history.append({
            "role": "assistant",
            "content": result.get('message', 'Edit completed'),
            "plan": plan
        })
        
        return result
        
        # Step 5: Learn from this interaction
        if result['success']:
            self._update_learning(user_prompt, plan, result)
        
        # Update conversation history
        self.conversation_history.append({
            "role": "assistant",
            "content": result.get('message', 'Edit completed'),
            "plan": plan
        })
        
        return result
    
    def _analyze_intent(self, user_prompt: str) -> Dict[str, Any]:
        """
        Analyze user intent from the prompt
        
        Returns:
            Intent dictionary with type, complexity, and required tools
        """
        # Simple keyword-based analysis for MVP
        # In production, this would use the local LLM
        
        intent = {
            "type": "unknown",
            "complexity": "medium",
            "tools_needed": [],
            "requires_vision": False
        }
        
        prompt_lower = user_prompt.lower()
        
        # Detect intent type
        if any(word in prompt_lower for word in ["cut", "trim", "split"]):
            intent["type"] = "cut"
            intent["tools_needed"].append("cut_video")
            intent["complexity"] = "low"
        
        elif any(word in prompt_lower for word in ["effect", "filter", "style"]):
            intent["type"] = "effect"
            intent["tools_needed"].append("apply_effect")
            intent["complexity"] = "medium"
        
        elif any(word in prompt_lower for word in ["custom", "code", "vfx"]):
            intent["type"] = "custom"
            intent["tools_needed"].append("run_python_code")
            intent["complexity"] = "high"
            intent["requires_vision"] = True
        
        elif any(word in prompt_lower for word in ["analyze", "what", "describe"]):
            intent["type"] = "analyze"
            intent["tools_needed"].append("analyze_video")
            intent["requires_vision"] = True
        
        else:
            # Complex request - requires Gemini
            intent["type"] = "complex"
            intent["complexity"] = "high"
            intent["requires_vision"] = True
        
        return intent
    
    def _should_consult_gemini(self, intent: Dict, user_prompt: str) -> bool:
        """
        Decide whether to consult Gemini or handle locally
        
        Args:
            intent: Analyzed intent from user prompt
            user_prompt: Original user prompt
        
        Returns:
            True if should consult Gemini, False if can handle locally
        """
        # Always consult Gemini if:
        # 1. Vision analysis is required
        # 2. Complexity is high
        # 3. Our confidence is below threshold
        # 4. No similar memory exists
        
        if intent.get("requires_vision"):
            return True
        
        if intent.get("complexity") == "high":
            return True
        
        gemini_threshold = self.config['agent'].get('gemini_threshold', 0.6)
        if self.confidence_score < gemini_threshold:
            return True
        
        # Check memory for similar requests
        if self.memory_bank:
            similar_memories = self.memory_bank.retrieve_similar(user_prompt, top_k=1)
            if similar_memories and similar_memories[0]['similarity'] > 0.85:
                self.logger.info("Found similar memory, handling locally")
                return False
        
        return True
    
    def _consult_gemini_for_plan(self, user_prompt: str, student_pre_analysis: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Consult Gemini Vision for comprehensive analysis and plan generation
        Uses SINGLE API CALL for everything: analysis + plan + custom code
        
        Args:
            user_prompt: User's request
            student_pre_analysis: Optional pre-analysis from student model
        
        Returns:
            Complete editing plan with analysis and custom code
        """
        self.logger.info("Consulting Gemini for comprehensive plan...")
        self.gemini_consultations += 1
        
        # Get current media files
        media_files = []
        if self.current_video:
            media_files = [self.current_video] if isinstance(self.current_video, str) else self.current_video
        
        if not media_files:
            self.logger.warning("No media files available for analysis")
            return {
                "source": "gemini",
                "error": "No media files provided",
                "user_prompt": user_prompt,
                "operations": [],
                "confidence": 0.0
            }
        
        # Retrieve relevant memories for context
        memory_context = ""
        if self.memory_bank:
            memories = self.memory_bank.retrieve_similar(user_prompt, top_k=3)
            if memories:
                memory_context = "Similar successful edits:\n"
                for i, mem in enumerate(memories, 1):
                    memory_context += f"{i}. Request: {mem.get('prompt', 'N/A')}\n"
                    memory_context += f"   Plan: {mem.get('plan_summary', 'N/A')}\n"
                    memory_context += f"   Confidence: {mem.get('confidence', 0):.2f}\n\n"
        
        # Add student pre-analysis to context
        if student_pre_analysis:
            memory_context += "\n\n=== LOCAL MODEL PRE-ANALYSIS ===\n"
            memory_context += f"Visual: {student_pre_analysis.get('visual_analysis', {}).get('overall_content', 'N/A')}\n"
            memory_context += f"Scenes: {student_pre_analysis.get('scene_understanding', {}).get('num_scenes', 0)}\n"
            memory_context += f"Audio: {student_pre_analysis.get('audio_analysis', {}).get('transcription', 'N/A')[:100]}\n"
            if student_pre_analysis.get('editing_suggestions'):
                memory_context += f"Suggestions: {', '.join(student_pre_analysis['editing_suggestions'][:3])}\n"
        
        # Get available tools
        available_tools = self.tool_selector.get_available_tools() if self.tool_selector else []
        
        # Make comprehensive API call to Gemini
        try:
            result = self.gemini_client.comprehensive_media_analysis(
                media_paths=media_files,
                user_request=user_prompt,
                available_tools=available_tools,
                memory_context=memory_context if memory_context else None
            )
            
            if not result.get('success'):
                raise Exception(result.get('error', 'Unknown error'))
            
            # Extract the editing plan from comprehensive response
            editing_plan = result.get('editing_plan', {})
            analysis = result.get('analysis', {})
            custom_code = result.get('custom_code', {})
            
            # Build plan structure
            plan = {
                "source": "gemini",
                "user_prompt": user_prompt,
                "media_files": media_files,
                "analysis": analysis,
                "objective": editing_plan.get('objective', ''),
                "style": editing_plan.get('style', ''),
                "operations": editing_plan.get('operations', []),
                "custom_code": custom_code,
                "recommendations": result.get('recommendations', {}),
                "estimated_duration": editing_plan.get('total_estimated_time', 0),
                "complexity": editing_plan.get('complexity', 'medium'),
                "confidence": 0.9,
                "token_usage": result.get('token_usage', {}),
                "raw_response": result.get('raw_response', '')
            }
            
            self.logger.info(
                f"Comprehensive plan generated: {len(plan['operations'])} operations, "
                f"complexity: {plan['complexity']}"
            )
            
            # Log custom code if generated
            if custom_code.get('needed') and custom_code.get('functions'):
                self.logger.info(
                    f"Custom VFX code generated: {len(custom_code['functions'])} functions"
                )
            
            return plan
            
        except Exception as e:
            self.logger.error(f"Gemini consultation failed: {e}", exc_info=True)
            return {
                "source": "gemini",
                "error": str(e),
                "user_prompt": user_prompt,
                "media_files": media_files,
                "operations": [],
                "confidence": 0.0
            }
    
    def _generate_plan_locally(self, user_prompt: str, intent: Dict) -> Dict[str, Any]:
        """
        Generate plan using trained local LLM planner (the 'brain')
        Uses the student model that learned from Gemini
        
        Returns:
            Editing plan generated by local LLM or rule-based fallback
        """
        self.logger.info("Generating plan locally...")
        
        # Check if local planner is available and trained
        if (self.training_orchestrator and 
            hasattr(self.training_orchestrator, 'trainer') and
            hasattr(self.training_orchestrator.trainer, 'local_planner') and
            self.training_orchestrator.trainer.local_planner.is_trained):
            
            try:
                # Analyze video with local reasoner first
                video_analysis = {}
                if self.current_video:
                    video_path = self.current_video[0] if isinstance(self.current_video, list) else self.current_video
                    
                    self.logger.info("Analyzing with local reasoner...")
                    student_result = self.training_orchestrator.analyze_with_student(
                        video_path=video_path,
                        user_prompt=user_prompt
                    )
                    video_analysis = student_result.get('analysis', {})
                
                # Generate plan with trained local LLM
                self.logger.info("🧠 Generating plan with trained student LLM...")
                available_tools = self.tool_selector.get_available_tools() if self.tool_selector else []
                
                plan = self.training_orchestrator.trainer.local_planner.generate_plan(
                    user_prompt=user_prompt,
                    video_analysis=video_analysis,
                    available_tools=available_tools
                )
                
                # Add metadata
                plan['source'] = 'local_llm'
                plan['user_prompt'] = user_prompt
                plan['video_path'] = self.current_video
                if 'confidence' not in plan:
                    plan['confidence'] = 0.8
                
                self.logger.info("✓ Plan generated by trained local LLM")
                return plan
                
            except Exception as e:
                self.logger.warning(f"Local LLM planning failed: {e}, falling back to rules")
        
        # Fallback: Rule-based planning (when not trained yet)
        self.logger.info("Using rule-based planning (student not trained yet)...")
        
        plan = {
            "source": "local",
            "user_prompt": user_prompt,
            "video_path": self.current_video,
            "operations": [],
            "estimated_duration": 0,
            "confidence": self.confidence_score
        }
        
        # Generate operations based on intent
        for tool_name in intent.get("tools_needed", []):
            operation = {
                "tool": tool_name,
                "parameters": {}
            }
            plan["operations"].append(operation)
        
        return plan
    
    def _execute_plan(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the generated plan using the execution engine
        
        Returns:
            Execution result with success status and output paths
        """
        self.logger.info("Executing plan with execution engine...")
        
        result = {
            "success": False,
            "message": "",
            "output_path": None,
            "operations_completed": [],
            "errors": []
        }
        
        try:
            # Check if executor is initialized
            if not self.executor:
                self.logger.warning("Executor not initialized, initializing now...")
                from src.execution.execution_engine import ExecutionEngine
                self.executor = ExecutionEngine(self.config.get('video', {}))
            
            # Execute the plan
            exec_result = self.executor.execute_plan(plan)
            
            # Merge results
            result.update(exec_result)
            
            if result['success']:
                self.successful_edits += 1
                self.logger.info(f"✓ Execution successful: {len(result['operations_completed'])} operations")
            else:
                self.logger.error(f"✗ Execution failed: {result.get('message')}")
            
        except Exception as e:
            self.logger.error(f"Execution failed: {e}", exc_info=True)
            result["errors"].append(str(e))
            result["message"] = f"Execution failed: {e}"
        
        return result
    
    def _update_learning(self, user_prompt: str, plan: Dict, result: Dict, student_analysis: Optional[Dict] = None):
        """
        Update the learning system with successful edits
        Records training data for knowledge distillation
        """
        if not self.config['agent'].get('enable_learning', True):
            return
        
        self.logger.info("Updating learning system...")
        
        # Save to memory bank
        if self.memory_bank and result['success']:
            self.memory_bank.add_memory({
                "prompt": user_prompt,
                "plan": plan,
                "result": result,
                "confidence": plan.get("confidence", 0.5)
            })
        
        # Record training sample for distillation
        if self.training_orchestrator and result['success']:
            # Extract media info
            media_info = []
            if self.current_video:
                for path in (self.current_video if isinstance(self.current_video, list) else [self.current_video]):
                    media_info.append({
                        'path': path,
                        'type': self._detect_media_type(path)
                    })
            
            # Calculate confidence based on execution results
            confidence = self._calculate_edit_confidence(plan, result)
            
            # Include comparative learning data for training
            training_plan = plan.copy()
            if plan.get('comparative_learning'):
                training_plan['learning_insights'] = {
                    'comparison': plan['comparative_learning'],
                    'student_learned': plan['comparative_learning'].get('differences', []),
                    'alignment_score': plan['comparative_learning'].get('alignment_score', 0)
                }
            
            # Record successful edit with comparison data
            self.training_orchestrator.record_successful_edit(
                user_prompt=user_prompt,
                media_info=media_info,
                gemini_analysis=plan.get('analysis', {}),
                gemini_plan=training_plan,
                execution_result=result,
                confidence=confidence
            )
        
        # Update confidence score (simple average for MVP)
        if plan.get("confidence"):
            self.confidence_score = (self.confidence_score * 0.9 + plan["confidence"] * 0.1)
        
        self.logger.info(f"Updated confidence score: {self.confidence_score:.2f}")
    
    def _estimate_complexity(self, user_prompt: str) -> str:
        """Estimate task complexity"""
        prompt_lower = user_prompt.lower()
        
        # Simple heuristics
        if any(w in prompt_lower for w in ['just', 'simple', 'quick', 'only']):
            return 'simple'
        
        if any(w in prompt_lower for w in ['custom', 'complex', 'advanced', 'multiple']):
            return 'complex'
        
        return 'medium'
    
    def _detect_media_type(self, path: str) -> str:
        """Detect media type from file path"""
        ext = Path(path).suffix.lower()
        
        if ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
            return 'video'
        elif ext in ['.mp3', '.wav', '.aac', '.flac', '.ogg']:
            return 'audio'
        elif ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']:
            return 'image'
        
        return 'unknown'
    
    def _calculate_edit_confidence(self, plan: Dict, result: Dict) -> float:
        """Calculate confidence score for training sample"""
        confidence = 0.8  # Base confidence
        
        # Increase if all operations succeeded
        if result.get('success') and not result.get('errors'):
            confidence += 0.1
        
        # Increase if plan had high confidence
        if plan.get('confidence', 0) > 0.8:
            confidence += 0.05
        
        # Decrease if there were warnings
        if result.get('warnings'):
            confidence -= 0.05
        
        return min(1.0, max(0.0, confidence))
    
    def get_training_stats(self) -> Dict:
        """Get training and distillation statistics"""
        if not self.training_orchestrator:
            return {'error': 'Training orchestrator not initialized'}
        
        return self.training_orchestrator.get_training_progress()
    
    def train_local_model(self, num_epochs: int = 3):
        """Manually trigger training of local model"""
        if not self.training_orchestrator:
            self.logger.warning("Training orchestrator not initialized")
            return
        
        self.training_orchestrator.train_student(num_epochs=num_epochs)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics and performance metrics"""
        return {
            "total_edits": self.successful_edits,
            "gemini_consultations": self.gemini_consultations,
            "confidence_score": self.confidence_score,
            "conversation_length": len(self.conversation_history),
            "current_video": self.current_video
        }
    
    def _compare_analyses(
        self,
        student_analysis: Dict,
        gemini_analysis: Dict,
        gemini_plan: Dict
    ) -> Dict:
        """
        Compare student's analysis with Gemini's to find learning opportunities
        This helps student understand what Gemini sees that it doesn't
        
        Args:
            student_analysis: Student's independent video analysis
            gemini_analysis: Gemini's video analysis
            gemini_plan: Gemini's editing plan
        
        Returns:
            Comparison results with differences and alignment score
        """
        differences = []
        insights = []
        
        # Compare visual understanding
        student_visual = student_analysis.get('visual_analysis', {})
        gemini_visual = gemini_analysis.get('content_analysis', {})
        
        student_content = student_visual.get('overall_content', '').lower()
        gemini_content = str(gemini_visual).lower()
        
        # Check if student missed key elements Gemini saw
        gemini_keywords = set(gemini_content.split())
        student_keywords = set(student_content.split())
        
        missed_concepts = gemini_keywords - student_keywords
        if len(missed_concepts) > 3:
            top_missed = list(missed_concepts)[:5]
            differences.append(
                f"Gemini identified concepts student missed: {', '.join(top_missed)}"
            )
            insights.append(f"Pay attention to: {', '.join(top_missed)}")
        
        # Compare scene understanding
        student_scenes = student_analysis.get('scene_understanding', {}).get('num_scenes', 0)
        gemini_mentions_scenes = 'scene' in gemini_content or 'shot' in gemini_content
        
        if gemini_mentions_scenes and student_scenes > 0:
            differences.append(
                f"Both detected scene structure (student: {student_scenes} scenes)"
            )
            insights.append("Scene detection aligned with Gemini")
        elif gemini_mentions_scenes and student_scenes == 0:
            differences.append(
                "Gemini detected scene changes, student needs improvement"
            )
            insights.append("Improve scene detection sensitivity")
        
        # Compare audio understanding
        student_audio = student_analysis.get('audio_analysis', {})
        student_has_speech = student_audio.get('has_speech', False)
        student_transcript = student_audio.get('transcription', '').lower()
        
        gemini_mentions_audio = any(word in gemini_content for word in ['audio', 'sound', 'speech', 'voice', 'music'])
        
        if gemini_mentions_audio and not student_has_speech:
            differences.append(
                "Gemini detected audio elements, student audio analysis may need adjustment"
            )
            insights.append("Review audio detection thresholds")
        elif student_transcript and len(student_transcript) > 10:
            differences.append(
                f"Student transcribed: '{student_transcript[:50]}...'"
            )
            insights.append("Audio transcription working well")
        
        # Understand Gemini's editing intent
        gemini_operations = gemini_plan.get('operations', [])
        if gemini_operations:
            operation_intents = []
            for op in gemini_operations:
                tool = op.get('tool', '')
                params = op.get('parameters', {})
                
                # Extract why Gemini chose this operation
                if tool == 'cut_video':
                    if student_scenes > 1:
                        operation_intents.append(
                            f"Cut operation aligned with {student_scenes} detected scenes"
                        )
                    else:
                        operation_intents.append(
                            "Cut operation - student should analyze timing better"
                        )
                
                elif tool == 'apply_effect':
                    effect_type = params.get('effect_type', 'unknown')
                    consistency = student_analysis.get('scene_understanding', {}).get('scene_consistency', 1.0)
                    
                    if consistency < 0.7 and effect_type in ['transition', 'fade']:
                        operation_intents.append(
                            f"{effect_type} effect makes sense for low consistency ({consistency:.2f})"
                        )
                    else:
                        operation_intents.append(
                            f"Gemini chose {effect_type} - understanding creative intent"
                        )
                
                elif tool == 'add_text' or tool == 'add_audio':
                    operation_intents.append(
                        f"{tool} - enhancement operation, student should consider suggesting these"
                    )
            
            if operation_intents:
                differences.extend(operation_intents[:3])
                insights.append("Learning Gemini's operation selection logic")
        
        # Calculate alignment score (0-1)
        alignment_score = 0.0
        
        # Visual alignment
        if student_keywords and gemini_keywords:
            common_keywords = student_keywords & gemini_keywords
            alignment_score += 0.3 * (len(common_keywords) / max(len(gemini_keywords), 1))
        
        # Scene alignment
        if student_scenes > 0 and gemini_mentions_scenes:
            alignment_score += 0.2
        
        # Audio alignment
        if (student_has_speech and gemini_mentions_audio) or (not student_has_speech and not gemini_mentions_audio):
            alignment_score += 0.2
        
        # Operation understanding
        if gemini_operations:
            alignment_score += 0.3
        
        alignment_score = min(1.0, alignment_score)
        
        self.logger.info(f"📊 Student-Gemini alignment: {alignment_score:.2f}")
        
        return {
            'differences': differences,
            'insights': insights,
            'alignment_score': alignment_score,
            'student_missed': list(missed_concepts)[:10] if missed_concepts else [],
            'areas_to_improve': self._identify_improvement_areas(student_analysis, gemini_analysis, alignment_score)
        }
    
    def _identify_improvement_areas(
        self,
        student_analysis: Dict,
        gemini_analysis: Dict,
        alignment_score: float
    ) -> List[str]:
        """Identify specific areas where student needs improvement"""
        areas = []
        
        if alignment_score < 0.5:
            areas.append("Overall analysis quality needs significant improvement")
        
        student_visual = student_analysis.get('visual_analysis', {})
        if not student_visual or not student_visual.get('overall_content'):
            areas.append("Visual content understanding")
        
        student_scenes = student_analysis.get('scene_understanding', {})
        if not student_scenes or student_scenes.get('num_scenes', 0) == 0:
            areas.append("Scene detection and segmentation")
        
        student_audio = student_analysis.get('audio_analysis', {})
        if not student_audio or not student_audio.get('transcription'):
            areas.append("Audio transcription accuracy")
        
        suggestions = student_analysis.get('editing_suggestions', [])
        if not suggestions or len(suggestions) < 2:
            areas.append("Generating editing suggestions")
        
        return areas
    
    def _extract_operation_intent(
        self,
        operation: Dict,
        gemini_analysis: Dict,
        comparison: Dict
    ) -> Dict:
        """
        Extract Gemini's intent for this specific operation
        Helps student understand WHY Gemini chose this
        """
        tool = operation.get('tool', '')
        params = operation.get('parameters', {})
        
        intent = {
            'tool': tool,
            'reasoning': [],
            'context': {}
        }
        
        # Analyze why Gemini chose this tool based on analysis
        analysis_content = str(gemini_analysis).lower()
        
        if tool == 'cut_video':
            intent['reasoning'].append("Trimming or segmenting video")
            if 'scene' in analysis_content:
                intent['reasoning'].append("Based on scene structure")
                intent['context']['scene_aware'] = True
            if params.get('start_time') is not None:
                intent['reasoning'].append(f"Cutting at {params['start_time']}s")
        
        elif tool == 'apply_effect':
            effect = params.get('effect_type', 'unknown')
            intent['reasoning'].append(f"Applying {effect} effect")
            
            if 'transition' in analysis_content or effect in ['fade', 'dissolve']:
                intent['reasoning'].append("For smooth transitions")
                intent['context']['transition_needed'] = True
            
            if 'enhance' in analysis_content or effect in ['brightness', 'contrast']:
                intent['reasoning'].append("To enhance visual quality")
                intent['context']['enhancement'] = True
        
        elif tool == 'add_audio':
            intent['reasoning'].append("Adding or replacing audio")
            if 'music' in analysis_content:
                intent['reasoning'].append("Background music requested")
                intent['context']['music_track'] = True
        
        elif tool == 'add_text':
            intent['reasoning'].append("Adding text overlay")
            if 'title' in analysis_content or 'caption' in analysis_content:
                intent['reasoning'].append("For titles or captions")
                intent['context']['text_purpose'] = 'title_or_caption'
        
        elif tool == 'merge_videos':
            intent['reasoning'].append("Concatenating multiple clips")
            intent['context']['multi_clip'] = True
        
        # Add comparison insights
        if comparison.get('insights'):
            intent['learning_notes'] = comparison['insights'][:2]
        
        return intent
    
    def reset(self):
        """Reset the agent state"""
        self.conversation_history = []
        self.current_video = None
        self.current_plan = None
        self.execution_context = {}
        self.logger.info("Agent state reset")
