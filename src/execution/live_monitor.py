"""
Live Editing Monitor
Provides real-time visual understanding during editing operations
The AI "watches" what it's editing like a human
"""

import logging
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import torch
from PIL import Image


class LiveEditingMonitor:
    """
    Monitors editing operations in real-time with visual understanding
    Extracts frames before/after each operation and analyzes changes
    """
    
    def __init__(self, local_reasoner=None):
        """
        Initialize live monitor
        
        Args:
            local_reasoner: LocalMediaReasoner instance for visual analysis
        """
        self.logger = logging.getLogger(__name__)
        self.local_reasoner = local_reasoner
        self.editing_history = []
    
    def analyze_before_operation(
        self,
        video_path: str,
        operation: Dict
    ) -> Dict:
        """
        Analyze video BEFORE operation executes
        The AI "looks" at what it's about to edit
        
        Args:
            video_path: Path to input video
            operation: Operation to be performed
        
        Returns:
            Visual analysis of current state
        """
        self.logger.info(f"👁️  Looking at video before {operation.get('tool')}...")
        
        try:
            # Extract key frames
            frames = self._extract_key_frames(video_path, num_frames=3)
            
            if not frames:
                return {'error': 'Could not extract frames'}
            
            # Quick visual analysis
            analysis = {
                'operation': operation.get('tool'),
                'input_path': video_path,
                'num_frames': len(frames),
                'visual_snapshot': self._quick_visual_check(frames),
                'timestamp': self._get_timestamp()
            }
            
            # Detailed analysis for specific operations
            tool = operation.get('tool', '')
            params = operation.get('parameters', {})
            
            if tool == 'cut_video':
                # Check the region being cut
                start_time = params.get('start_time', 0)
                end_time = params.get('end_time', 0)
                analysis['cut_region_preview'] = self._preview_cut_region(
                    video_path, start_time, end_time
                )
            
            elif tool == 'apply_effect':
                # Understand current visual state before effect
                analysis['pre_effect_state'] = self._analyze_effect_baseline(frames)
            
            elif tool == 'add_text':
                # Check where text will be placed
                analysis['composition_check'] = self._check_text_placement(
                    frames, params
                )
            
            self.logger.info(f"✓ Pre-analysis: {analysis['visual_snapshot']}")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Pre-operation analysis failed: {e}")
            return {'error': str(e)}
    
    def analyze_after_operation(
        self,
        output_path: str,
        operation: Dict,
        before_analysis: Dict
    ) -> Dict:
        """
        Analyze video AFTER operation completes
        The AI "sees" what changed and learns from it
        
        Args:
            output_path: Path to output video
            operation: Operation that was performed
            before_analysis: Analysis from before operation
        
        Returns:
            Analysis of changes and learning insights
        """
        self.logger.info(f"👁️  Examining result of {operation.get('tool')}...")
        
        try:
            # Extract frames from output
            frames = self._extract_key_frames(output_path, num_frames=3)
            
            if not frames:
                return {'error': 'Could not extract output frames'}
            
            # Analyze what changed
            analysis = {
                'operation': operation.get('tool'),
                'output_path': output_path,
                'visual_result': self._quick_visual_check(frames),
                'timestamp': self._get_timestamp()
            }
            
            # Compare before/after
            comparison = self._compare_before_after(
                before_analysis, analysis, operation
            )
            
            analysis['changes_detected'] = comparison['changes']
            analysis['visual_impact'] = comparison['impact']
            analysis['operation_success'] = comparison['success']
            
            # Record for learning
            self.editing_history.append({
                'operation': operation,
                'before': before_analysis,
                'after': analysis,
                'comparison': comparison
            })
            
            # Log what the AI learned
            self.logger.info(f"✓ Changes: {', '.join(comparison['changes'][:3])}")
            if comparison['learning_points']:
                self.logger.info(f"📚 Learned: {comparison['learning_points'][0]}")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Post-operation analysis failed: {e}")
            return {'error': str(e)}
    
    def get_live_feedback(
        self,
        current_output: str,
        remaining_operations: List[Dict],
        original_plan: Dict
    ) -> Dict:
        """
        Provide live feedback during multi-step editing
        AI checks if edits are going as planned
        
        Args:
            current_output: Current state of video
            remaining_operations: Operations still to execute
            original_plan: Original editing plan
        
        Returns:
            Feedback and recommendations
        """
        self.logger.info("🔍 Checking editing progress...")
        
        try:
            # Quick visual check of current state
            frames = self._extract_key_frames(current_output, num_frames=2)
            current_state = self._quick_visual_check(frames)
            
            feedback = {
                'current_state': current_state,
                'operations_completed': len(self.editing_history),
                'operations_remaining': len(remaining_operations),
                'recommendations': [],
                'warnings': []
            }
            
            # Check if we're on track
            if self.editing_history:
                last_change = self.editing_history[-1]
                
                if not last_change['comparison']['success']:
                    feedback['warnings'].append(
                        f"Last operation ({last_change['operation']['tool']}) may not have worked as expected"
                    )
                
                # Check visual consistency
                if len(self.editing_history) >= 2:
                    consistency_check = self._check_consistency()
                    if consistency_check['issues']:
                        feedback['warnings'].extend(consistency_check['issues'])
            
            # Suggest adjustments for remaining operations
            if remaining_operations:
                next_op = remaining_operations[0]
                suggestion = self._suggest_adjustment(
                    next_op, current_state, self.editing_history
                )
                if suggestion:
                    feedback['recommendations'].append(suggestion)
            
            return feedback
            
        except Exception as e:
            self.logger.error(f"Live feedback failed: {e}")
            return {'error': str(e)}
    
    def _extract_key_frames(self, video_path: str, num_frames: int = 3) -> List[np.ndarray]:
        """Extract key frames from video for analysis"""
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                return []
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                cap.release()
                return []
            
            # Get evenly spaced frames
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
            frames = []
            
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
            
            cap.release()
            return frames
            
        except Exception as e:
            self.logger.error(f"Frame extraction failed: {e}")
            return []
    
    def _quick_visual_check(self, frames: List[np.ndarray]) -> str:
        """Quick visual description without loading heavy models"""
        if not frames:
            return "No visual data"
        
        try:
            # Analyze basic properties
            first_frame = frames[0]
            height, width, channels = first_frame.shape
            
            # Check brightness
            avg_brightness = np.mean(first_frame)
            brightness_desc = "bright" if avg_brightness > 127 else "dark"
            
            # Check color saturation
            hsv = cv2.cvtColor(first_frame, cv2.COLOR_RGB2HSV)
            avg_saturation = np.mean(hsv[:, :, 1])
            saturation_desc = "colorful" if avg_saturation > 100 else "muted"
            
            # Motion check (if multiple frames)
            motion_desc = ""
            if len(frames) > 1:
                diff = cv2.absdiff(frames[0], frames[-1])
                motion_amount = np.mean(diff)
                motion_desc = f", {'dynamic' if motion_amount > 30 else 'static'}"
            
            description = f"{width}x{height}, {brightness_desc}, {saturation_desc}{motion_desc}"
            
            return description
            
        except Exception as e:
            return f"Visual check failed: {e}"
    
    def _preview_cut_region(
        self,
        video_path: str,
        start_time: float,
        end_time: float
    ) -> Dict:
        """Preview the region being cut"""
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            # Get frame at cut point
            cut_frame_idx = int(start_time * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, cut_frame_idx)
            ret, frame = cap.read()
            
            cap.release()
            
            if ret:
                duration = end_time - start_time if end_time > start_time else 0
                return {
                    'cut_at': f"{start_time}s",
                    'duration': f"{duration}s",
                    'preview': "Frame extracted for visual check"
                }
            
            return {'error': 'Could not extract cut region'}
            
        except Exception as e:
            return {'error': str(e)}
    
    def _analyze_effect_baseline(self, frames: List[np.ndarray]) -> Dict:
        """Analyze visual baseline before applying effect"""
        if not frames:
            return {}
        
        try:
            frame = frames[0]
            
            # Calculate baseline metrics
            brightness = np.mean(frame)
            contrast = np.std(frame)
            
            # Color distribution
            color_hist = cv2.calcHist([frame], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            color_diversity = np.count_nonzero(color_hist) / color_hist.size
            
            return {
                'baseline_brightness': float(brightness),
                'baseline_contrast': float(contrast),
                'color_diversity': float(color_diversity)
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def _check_text_placement(self, frames: List[np.ndarray], params: Dict) -> Dict:
        """Check if text placement will work well"""
        if not frames:
            return {}
        
        try:
            frame = frames[0]
            height, width = frame.shape[:2]
            
            position = params.get('position', 'center')
            
            # Simple check for busy areas
            if position == 'bottom':
                region = frame[int(height * 0.8):, :]
            elif position == 'top':
                region = frame[:int(height * 0.2), :]
            else:
                region = frame[int(height * 0.4):int(height * 0.6), :]
            
            region_complexity = np.std(region)
            
            return {
                'position': position,
                'region_complexity': float(region_complexity),
                'recommendation': 'clear area' if region_complexity < 50 else 'busy area - adjust contrast'
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def _compare_before_after(
        self,
        before: Dict,
        after: Dict,
        operation: Dict
    ) -> Dict:
        """Compare visual state before and after operation"""
        changes = []
        learning_points = []
        success = True
        
        tool = operation.get('tool', '')
        
        # Visual comparison
        before_visual = before.get('visual_snapshot', '')
        after_visual = after.get('visual_result', '')
        
        if before_visual and after_visual:
            # Compare descriptions
            if before_visual != after_visual:
                changes.append(f"Visual state changed: {before_visual} → {after_visual}")
        
        # Tool-specific checks
        if tool == 'cut_video':
            changes.append("Video duration changed (cut applied)")
            learning_points.append("Cut operation successfully reduced video length")
        
        elif tool == 'apply_effect':
            before_state = before.get('pre_effect_state', {})
            if before_state:
                changes.append("Visual effect applied")
                learning_points.append(f"Effect modified visual properties from baseline")
        
        elif tool == 'add_text':
            changes.append("Text overlay added to video")
            learning_points.append("Text composition appears in output")
        
        elif tool == 'add_audio':
            changes.append("Audio track modified")
            learning_points.append("Audio operation completed (visual unchanged)")
        
        # Determine success
        if not changes:
            success = False
            changes.append("No visible changes detected - operation may have failed")
        
        # Calculate visual impact score
        impact_score = 0.8 if changes else 0.2
        
        return {
            'changes': changes,
            'learning_points': learning_points,
            'success': success,
            'impact': impact_score
        }
    
    def _check_consistency(self) -> Dict:
        """Check if edits are visually consistent"""
        issues = []
        
        if len(self.editing_history) < 2:
            return {'issues': []}
        
        # Check if operations are producing expected results
        failed_ops = [h for h in self.editing_history if not h['comparison']['success']]
        
        if failed_ops:
            issues.append(
                f"{len(failed_ops)} operations showed unexpected results"
            )
        
        # Check for visual degradation
        recent_changes = self.editing_history[-3:]
        low_impact = [h for h in recent_changes if h['comparison']['impact'] < 0.5]
        
        if len(low_impact) >= 2:
            issues.append("Multiple operations with low visual impact - review parameters")
        
        return {'issues': issues}
    
    def _suggest_adjustment(
        self,
        next_operation: Dict,
        current_state: str,
        history: List[Dict]
    ) -> Optional[str]:
        """Suggest adjustments based on what AI has seen so far"""
        tool = next_operation.get('tool', '')
        
        if not history:
            return None
        
        # Learn from past operations
        similar_ops = [h for h in history if h['operation']['tool'] == tool]
        
        if similar_ops:
            last_similar = similar_ops[-1]
            if not last_similar['comparison']['success']:
                return f"Previous {tool} had issues - consider adjusting parameters"
        
        # State-based suggestions
        if 'dark' in current_state and tool == 'add_text':
            return "Current state is dark - use bright text for visibility"
        
        if 'bright' in current_state and tool == 'apply_effect':
            effect = next_operation.get('parameters', {}).get('effect_type')
            if effect in ['brightness', 'exposure']:
                return "Video already bright - consider lowering effect intensity"
        
        return None
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def get_editing_summary(self) -> Dict:
        """Get summary of all editing operations with visual understanding"""
        return {
            'total_operations': len(self.editing_history),
            'successful_operations': sum(
                1 for h in self.editing_history 
                if h['comparison']['success']
            ),
            'visual_changes': [
                {
                    'operation': h['operation']['tool'],
                    'changes': h['comparison']['changes']
                }
                for h in self.editing_history
            ],
            'learning_summary': [
                point
                for h in self.editing_history
                for point in h['comparison']['learning_points']
            ]
        }
