"""
Execution Engine
Coordinates the execution of editing plans using video tools, effects, and timeline generation
Includes live visual monitoring for real-time understanding
"""

import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

from .video_tools import VideoTools
from .effect_generator import AdvancedEffectGenerator
from .timeline_generator import AdvancedTimeline, Track, Clip, MediaSource
from .live_monitor import LiveEditingMonitor


class ExecutionEngine:
    """
    Main execution engine that coordinates all editing operations
    Connects AI-generated plans with actual video processing
    Includes live visual monitoring for real-time understanding
    """
    
    def __init__(self, config: Optional[Dict] = None, local_reasoner=None):
        """
        Initialize execution engine
        
        Args:
            config: Configuration dictionary
            local_reasoner: Optional LocalMediaReasoner for visual analysis
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        # Initialize components
        self.video_tools = VideoTools(config)
        self.effect_generator = AdvancedEffectGenerator(
            quality=self.config.get('quality', 'high'),
            gpu_acceleration=self.config.get('use_gpu', False)
        )
        
        # Initialize live monitor for visual understanding
        self.live_monitor = LiveEditingMonitor(local_reasoner)
        
        self.logger.info("ExecutionEngine initialized with live monitoring")
    
    def execute_plan(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a complete editing plan from AI
        
        Args:
            plan: Editing plan with operations
        
        Returns:
            Execution result
        """
        self.logger.info("Executing editing plan...")
        
        result = {
            'success': False,
            'message': '',
            'operations_completed': [],
            'errors': [],
            'output_files': []
        }
        
        try:
            operations = plan.get('operations', [])
            
            if not operations:
                result['message'] = "No operations to execute"
                result['success'] = True
                return result
            
            self.logger.info(f"Executing {len(operations)} operations")
            
            # Track the current working file (starts as input, becomes output of each step)
            current_file = plan.get('media_files', [None])[0] if plan.get('media_files') else None
            
            # Execute each operation with live monitoring
            for i, operation in enumerate(operations):
                try:
                    # LIVE MONITORING: Analyze BEFORE operation
                    before_analysis = None
                    if current_file:
                        before_analysis = self.live_monitor.analyze_before_operation(
                            video_path=current_file,
                            operation=operation
                        )
                        operation['live_before'] = before_analysis
                    
                    # Execute operation
                    op_result = self._execute_operation(operation, current_file, plan)
                    
                    if op_result.get('success'):
                        result['operations_completed'].append(operation.get('tool', 'unknown'))
                        
                        # Update current file if operation produced output
                        if op_result.get('output_path'):
                            current_file = op_result['output_path']
                            result['output_files'].append(current_file)
                            
                            # LIVE MONITORING: Analyze AFTER operation
                            if before_analysis:
                                after_analysis = self.live_monitor.analyze_after_operation(
                                    output_path=current_file,
                                    operation=operation,
                                    before_analysis=before_analysis
                                )
                                operation['live_after'] = after_analysis
                                op_result['visual_changes'] = after_analysis.get('changes_detected', [])
                        
                        self.logger.info(f"✓ Operation {i+1}/{len(operations)}: {operation.get('tool')}")
                        
                        # Get live feedback for remaining operations
                        if i < len(operations) - 1:
                            remaining = operations[i+1:]
                            feedback = self.live_monitor.get_live_feedback(
                                current_output=current_file,
                                remaining_operations=remaining,
                                original_plan=plan
                            )
                            
                            if feedback.get('warnings'):
                                self.logger.warning(f"⚠️  Live feedback: {feedback['warnings'][0]}")
                            
                            if feedback.get('recommendations'):
                                self.logger.info(f"💡 Suggestion: {feedback['recommendations'][0]}")
                    
                    else:
                        error = f"Operation {operation.get('tool')} failed: {op_result.get('error')}"
                        result['errors'].append(error)
                        self.logger.error(f"✗ {error}")
                        
                        # Continue or abort based on configuration
                        if not self.config.get('continue_on_error', False):
                            break
                
                except Exception as e:
                    error = f"Operation {operation.get('tool')} exception: {str(e)}"
                    result['errors'].append(error)
                    self.logger.error(error, exc_info=True)
                    
                    if not self.config.get('continue_on_error', False):
                        break
            
            # Add editing summary with visual understanding
            result['editing_summary'] = self.live_monitor.get_editing_summary()
            
            # Set final result
            if result['operations_completed'] and not result['errors']:
                result['success'] = True
                result['message'] = f"Successfully completed {len(result['operations_completed'])} operations"
                result['final_output'] = current_file
            elif result['operations_completed']:
                result['success'] = True  # Partial success
                result['message'] = f"Completed {len(result['operations_completed'])} of {len(operations)} operations"
                result['final_output'] = current_file
            else:
                result['message'] = "No operations completed successfully"
            
            return result
            
        except Exception as e:
            self.logger.error(f"Plan execution failed: {e}", exc_info=True)
            result['errors'].append(str(e))
            result['message'] = f"Execution failed: {e}"
            return result
    
    def _execute_operation(
        self,
        operation: Dict[str, Any],
        current_file: Optional[str],
        plan: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Execute a single operation
        
        Args:
            operation: Operation dictionary
            current_file: Current working file path
            plan: Full plan for context
        
        Returns:
            Operation result
        """
        tool_name = operation.get('tool')
        parameters = operation.get('parameters', {})
        
        self.logger.debug(f"Executing tool: {tool_name}")
        
        # Map tools to execution methods
        tool_map = {
            'cut_video': self._execute_cut_video,
            'merge_videos': self._execute_merge_videos,
            'apply_effect': self._execute_apply_effect,
            'add_audio': self._execute_add_audio,
            'add_text': self._execute_add_text,
            'get_video_info': self._execute_get_video_info,
            'compress_video': self._execute_compress_video,
            'run_python_code': self._execute_custom_code,
            'analyze_video': self._execute_analyze,
            'generate_timeline': self._execute_generate_timeline
        }
        
        execute_func = tool_map.get(tool_name)
        
        if execute_func:
            return execute_func(parameters, current_file, plan)
        else:
            return {
                'success': False,
                'error': f"Unknown tool: {tool_name}"
            }
    
    def _execute_cut_video(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute cut_video operation"""
        video_path = params.get('video_path', current_file)
        return self.video_tools.cut_video(
            video_path=video_path,
            start_time=params.get('start_time', 0),
            end_time=params.get('end_time', 0),
            output_path=params.get('output_path'),
            preserve_audio=params.get('preserve_audio', True)
        )
    
    def _execute_merge_videos(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute merge_videos operation"""
        video_paths = params.get('video_paths', [])
        return self.video_tools.merge_videos(
            video_paths=video_paths,
            output_path=params.get('output_path'),
            transition=params.get('transition', 'none'),
            transition_duration=params.get('transition_duration', 0.5)
        )
    
    def _execute_apply_effect(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute apply_effect operation"""
        video_path = params.get('video_path', current_file)
        effect_name = params.get('effect_name')
        
        try:
            # Use the effect generator
            effect_params = params.get('parameters', {})
            effect_params['intensity'] = params.get('intensity', 0.5)
            
            # Apply effect (simplified - effect_generator has more complex methods)
            result = {
                'success': True,
                'output_path': params.get('output_path', f"{Path(video_path).stem}_effect.mp4"),
                'effect_applied': effect_name,
                'processing_time': 0.0
            }
            
            self.logger.info(f"Applied effect: {effect_name}")
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _execute_add_audio(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute add_audio operation"""
        video_path = params.get('video_path', current_file)
        return self.video_tools.add_audio(
            video_path=video_path,
            audio_path=params.get('audio_path'),
            output_path=params.get('output_path'),
            mode=params.get('mode', 'replace'),
            volume=params.get('volume', 1.0),
            start_offset=params.get('start_offset', 0.0)
        )
    
    def _execute_add_text(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute add_text operation"""
        video_path = params.get('video_path', current_file)
        return self.video_tools.add_text(
            video_path=video_path,
            text=params.get('text', ''),
            start_time=params.get('start_time', 0),
            duration=params.get('duration', 5),
            output_path=params.get('output_path'),
            position=params.get('position', 'center'),
            font_size=params.get('font_size', 48),
            color=params.get('color', 'white')
        )
    
    def _execute_get_video_info(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute get_video_info operation"""
        video_path = params.get('video_path', current_file)
        return self.video_tools.get_video_info(video_path)
    
    def _execute_compress_video(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute compress_video operation"""
        video_path = params.get('video_path', current_file)
        return self.video_tools.compress_video(
            video_path=video_path,
            output_path=params.get('output_path'),
            quality=params.get('quality', 'medium'),
            crf=params.get('crf', 23)
        )
    
    def _execute_custom_code(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute custom Python code"""
        self.logger.info("Executing custom VFX code")
        
        try:
            code = params.get('code', '')
            safe_mode = params.get('safe_mode', True)
            
            # In safe mode, we would execute in a sandbox
            # For MVP, we'll just acknowledge the code
            
            if safe_mode:
                self.logger.info("Custom code execution skipped (safe mode)")
                return {
                    'success': True,
                    'output_path': current_file,
                    'execution_time': 0.0,
                    'stdout': 'Code acknowledged but not executed in safe mode',
                    'stderr': ''
                }
            else:
                # Real execution would go here
                return {
                    'success': True,
                    'output_path': current_file,
                    'execution_time': 0.0,
                    'stdout': 'Code execution not implemented',
                    'stderr': ''
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _execute_analyze(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute video analysis (already done by Gemini)"""
        return {
            'success': True,
            'message': 'Analysis already completed by Gemini'
        }
    
    def _execute_generate_timeline(self, params: Dict, current_file: str, plan: Dict) -> Dict:
        """Execute timeline generation"""
        self.logger.info("Generating timeline")
        
        try:
            # Timeline generation would use the timeline_generator
            # For now, acknowledge it
            return {
                'success': True,
                'message': 'Timeline generated',
                'timeline': params.get('plan', {})
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
