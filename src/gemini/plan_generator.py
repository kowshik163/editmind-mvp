"""
Plan Generator
Generates professional editing plans based on video analysis and user requests
"""

import logging
import json
from typing import Dict, List, Optional, Any


class PlanGenerator:
    """
    Generates detailed, executable editing plans using Gemini
    """
    
    def __init__(self, gemini_client, model_config: Dict):
        """
        Initialize plan generator
        
        Args:
            gemini_client: GeminiClient instance
            model_config: Model configuration with prompts and tools
        """
        self.logger = logging.getLogger(__name__)
        self.client = gemini_client
        self.model_config = model_config
        self.available_tools = [tool['name'] for tool in model_config.get('tools', [])]
        self.logger.info("PlanGenerator initialized")
    
    def generate_editing_plan(
        self,
        user_request: str,
        video_analysis: Dict[str, Any],
        memory_context: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive editing plan
        
        Args:
            user_request: User's editing request
            video_analysis: Analysis from VisionAnalyzer
            memory_context: Similar past edits from memory bank
        
        Returns:
            Detailed editing plan with operations
        """
        self.logger.info("Generating editing plan")
        
        # Build context from memory
        memory_text = ""
        if memory_context:
            memory_text = "\n\nPrevious similar edits:\n"
            for mem in memory_context[:3]:
                memory_text += f"- Request: {mem.get('prompt', '')}\n"
                memory_text += f"  Plan: {mem.get('plan_summary', '')}\n"
        
        # Build comprehensive prompt
        prompt = self._build_planning_prompt(
            user_request,
            video_analysis,
            memory_text
        )
        
        # Generate plan with JSON structure
        result = self.client.generate_json_response(
            prompt=prompt,
            schema=self._get_plan_schema()
        )
        
        if not result['success']:
            return {
                'success': False,
                'error': result.get('error', 'Plan generation failed')
            }
        
        # Validate and enhance plan
        plan = result['response']
        plan = self._validate_and_enhance_plan(plan)
        plan['user_request'] = user_request
        plan['video_analysis_summary'] = self._summarize_analysis(video_analysis)
        
        return plan
    
    def generate_timeline(
        self,
        plan: Dict[str, Any],
        video_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate detailed timeline from high-level plan
        
        Args:
            plan: Editing plan
            video_info: Video metadata (duration, fps, etc.)
        
        Returns:
            Detailed timeline with timestamps
        """
        self.logger.info("Generating detailed timeline")
        
        prompt = f"""
        Create a detailed editing timeline from this plan:
        
        PLAN:
        {json.dumps(plan, indent=2)}
        
        VIDEO INFO:
        Duration: {video_info.get('duration', 'unknown')}
        FPS: {video_info.get('fps', 30)}
        Resolution: {video_info.get('resolution', 'unknown')}
        
        Generate a timeline with:
        1. Exact timestamps for each operation
        2. Order of operations
        3. Parallel vs sequential operations
        4. Estimated processing time for each
        5. Dependencies between operations
        
        Respond in JSON:
        {{
            "timeline": [
                {{
                    "step": 1,
                    "operation": "cut_video",
                    "start_time": 0.0,
                    "end_time": 10.5,
                    "parameters": {{}},
                    "depends_on": [],
                    "estimated_time": "2s"
                }}
            ],
            "total_steps": 0,
            "estimated_total_time": "",
            "can_parallelize": []
        }}
        """
        
        result = self.client.generate_json_response(prompt)
        
        if result['success']:
            return result['response']
        
        return {
            'success': False,
            'error': 'Timeline generation failed'
        }
    
    def _build_planning_prompt(
        self,
        user_request: str,
        video_analysis: Dict,
        memory_context: str
    ) -> str:
        """Build comprehensive planning prompt"""
        
        # Extract key info from analysis
        analysis_summary = self._summarize_analysis(video_analysis)
        
        # Get available tools description
        tools_list = "\n".join([f"- {tool}" for tool in self.available_tools])
        
        prompt = f"""
        You are a professional video editor. Create a detailed editing plan.
        
        USER REQUEST:
        {user_request}
        
        VIDEO ANALYSIS:
        {analysis_summary}
        {memory_context}
        
        AVAILABLE TOOLS:
        {tools_list}
        
        Create a comprehensive editing plan that:
        1. Achieves the user's creative vision
        2. Uses appropriate tools from the available list
        3. Maintains professional quality standards
        4. Considers technical constraints
        5. Leverages the video's existing strengths
        6. Fixes identified issues
        
        Your plan should include:
        - Overall creative strategy
        - Step-by-step operations with specific parameters
        - Effect selections with intensity
        - Audio/music recommendations
        - Text/overlay placements
        - Transitions between clips
        - Color grading approach
        - Export settings
        
        For any advanced VFX not covered by standard tools, note them in "custom_vfx_needed".
        
        Think like a professional editor: What would make this video exceptional?
        
        Respond with a detailed JSON plan following the schema.
        """
        
        return prompt
    
    def _summarize_analysis(self, analysis: Dict[str, Any]) -> str:
        """Create concise summary of video analysis"""
        summary_parts = []
        
        if 'content' in analysis:
            summary_parts.append(f"Content: {analysis['content']}")
        
        if 'mood' in analysis:
            summary_parts.append(f"Mood: {analysis['mood']}")
        
        if 'style_category' in analysis:
            summary_parts.append(f"Style: {analysis['style_category']}")
        
        if 'quality_scores' in analysis:
            scores = analysis['quality_scores']
            if isinstance(scores, dict) and 'overall' in scores:
                summary_parts.append(f"Quality: {scores['overall']}/10")
        
        if 'issues' in analysis and analysis['issues']:
            summary_parts.append(f"Issues: {', '.join(analysis['issues'][:3])}")
        
        if 'key_moments' in analysis and analysis['key_moments']:
            summary_parts.append(f"Key moments: {len(analysis['key_moments'])}")
        
        return "\n".join(summary_parts) if summary_parts else str(analysis)
    
    def _get_plan_schema(self) -> Dict:
        """Get JSON schema for editing plan"""
        return {
            "creative_strategy": "string - Overall creative approach",
            "target_style": "string - Desired output style",
            "operations": [
                {
                    "step": "integer",
                    "tool": "string - Tool name from available tools",
                    "description": "string - What this step does",
                    "parameters": "object - Tool parameters",
                    "reasoning": "string - Why this step is needed"
                }
            ],
            "effects": [
                {
                    "effect_name": "string",
                    "intensity": "number 0-1",
                    "timing": "string - when to apply",
                    "reasoning": "string"
                }
            ],
            "audio_plan": {
                "background_music": "string - music style or none",
                "volume_adjustments": "string",
                "sound_effects": "array"
            },
            "text_overlays": [
                {
                    "text": "string",
                    "timestamp": "string",
                    "position": "string",
                    "style": "string"
                }
            ],
            "transitions": {
                "type": "string",
                "locations": "array - where to place"
            },
            "color_grading": {
                "approach": "string",
                "adjustments": "object"
            },
            "custom_vfx_needed": [
                "string - descriptions of effects not in standard tools"
            ],
            "estimated_output_duration": "string",
            "confidence_score": "number 0-1"
        }
    
    def _validate_and_enhance_plan(self, plan: Dict) -> Dict:
        """Validate plan and add metadata"""
        
        # Ensure required fields
        if 'operations' not in plan:
            plan['operations'] = []
        
        if 'creative_strategy' not in plan:
            plan['creative_strategy'] = "Standard editing approach"
        
        # Validate tool names
        valid_operations = []
        for op in plan.get('operations', []):
            if op.get('tool') in self.available_tools:
                valid_operations.append(op)
            else:
                self.logger.warning(f"Invalid tool in plan: {op.get('tool')}")
        
        plan['operations'] = valid_operations
        
        # Add metadata
        plan['success'] = True
        plan['total_operations'] = len(valid_operations)
        plan['requires_custom_vfx'] = len(plan.get('custom_vfx_needed', [])) > 0
        
        # Set confidence if not present
        if 'confidence_score' not in plan:
            plan['confidence_score'] = 0.8
        
        return plan
    
    def refine_plan(
        self,
        original_plan: Dict,
        feedback: str
    ) -> Dict[str, Any]:
        """
        Refine an existing plan based on feedback
        
        Args:
            original_plan: The original editing plan
            feedback: User feedback or issues encountered
        
        Returns:
            Refined plan
        """
        self.logger.info("Refining editing plan based on feedback")
        
        prompt = f"""
        Refine this editing plan based on feedback:
        
        ORIGINAL PLAN:
        {json.dumps(original_plan, indent=2)}
        
        FEEDBACK/ISSUES:
        {feedback}
        
        Create an improved plan that:
        1. Addresses the feedback
        2. Keeps what worked well
        3. Fixes any issues
        4. Maintains the original creative vision
        
        Respond with a complete, refined plan in JSON format.
        """
        
        result = self.client.generate_json_response(
            prompt=prompt,
            schema=self._get_plan_schema()
        )
        
        if result['success']:
            refined_plan = self._validate_and_enhance_plan(result['response'])
            refined_plan['refined_from_feedback'] = feedback
            return refined_plan
        
        return original_plan  # Return original if refinement fails
