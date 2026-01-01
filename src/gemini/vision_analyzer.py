"""
Vision Analyzer
Analyzes video and image content using Gemini Vision API
"""

import logging
import json
from typing import Dict, List, Optional, Any
from pathlib import Path


class VisionAnalyzer:
    """
    Analyzes media content and extracts detailed information
    """
    
    def __init__(self, gemini_client):
        """
        Initialize vision analyzer
        
        Args:
            gemini_client: GeminiClient instance
        """
        self.logger = logging.getLogger(__name__)
        self.client = gemini_client
        self.logger.info("VisionAnalyzer initialized")
    
    def analyze_video(
        self,
        video_path: str,
        user_request: str = "",
        analysis_type: str = "full"
    ) -> Dict[str, Any]:
        """
        Perform comprehensive video analysis
        
        Args:
            video_path: Path to video file
            user_request: User's editing request for context
            analysis_type: Type of analysis to perform
        
        Returns:
            Detailed analysis results
        """
        self.logger.info(f"Analyzing video: {video_path} (type: {analysis_type})")
        
        # Build analysis prompt based on type
        prompt = self._build_analysis_prompt(analysis_type, user_request)
        
        # Perform analysis
        result = self.client.analyze_media(
            file_path=video_path,
            prompt=prompt,
            context=f"User's editing request: {user_request}" if user_request else None
        )
        
        if not result['success']:
            return result
        
        # Parse response into structured format
        try:
            analysis = self._parse_analysis_response(result['response'], analysis_type)
            analysis['raw_response'] = result['response']
            analysis['file_path'] = video_path
            analysis['analysis_type'] = analysis_type
            return analysis
        except Exception as e:
            self.logger.error(f"Failed to parse analysis: {e}")
            return {
                'success': False,
                'error': str(e),
                'raw_response': result.get('response', '')
            }
    
    def analyze_multiple_videos(
        self,
        video_paths: List[str],
        user_request: str = ""
    ) -> Dict[str, Any]:
        """
        Analyze multiple videos together for batch editing
        
        Args:
            video_paths: List of video paths
            user_request: User's editing request
        
        Returns:
            Combined analysis
        """
        self.logger.info(f"Analyzing {len(video_paths)} videos together")
        
        prompt = f"""
        Analyze these {len(video_paths)} videos and provide a comprehensive analysis.
        
        For each video, identify:
        1. Content and theme
        2. Visual style and mood
        3. Key scenes and moments
        4. Technical quality (resolution, lighting, stability)
        5. How it relates to other videos
        
        Then provide:
        - Overall narrative or theme across all videos
        - Suggested editing order
        - Transition recommendations
        - Cohesive editing strategy
        
        User wants to: {user_request}
        
        Respond in JSON format with this structure:
        {{
            "individual_analyses": [
                {{
                    "video_index": 0,
                    "content": "",
                    "style": "",
                    "key_moments": [],
                    "quality": {{}},
                    "duration_estimate": ""
                }}
            ],
            "overall_analysis": {{
                "theme": "",
                "suggested_order": [],
                "transition_strategy": "",
                "editing_approach": ""
            }},
            "recommendations": []
        }}
        """
        
        result = self.client.analyze_multiple_media(
            file_paths=video_paths,
            prompt=prompt,
            context=f"Batch analysis for: {user_request}"
        )
        
        if result['success']:
            try:
                # Try to parse as JSON
                parsed = json.loads(result['response'])
                parsed['success'] = True
                parsed['files_analyzed'] = result['files_analyzed']
                return parsed
            except:
                # Return structured format with raw response
                return {
                    'success': True,
                    'files_analyzed': result['files_analyzed'],
                    'raw_analysis': result['response'],
                    'video_paths': video_paths
                }
        
        return result
    
    def detect_scenes(self, video_path: str) -> List[Dict[str, Any]]:
        """
        Detect distinct scenes in video
        
        Returns:
            List of scenes with timestamps and descriptions
        """
        prompt = """
        Analyze this video and detect distinct scenes.
        
        For each scene, provide:
        - Approximate timestamp (e.g., "0:00-0:15")
        - Scene description
        - Visual characteristics (lighting, colors, composition)
        - Action or content
        - Mood/emotion
        
        Respond in JSON format:
        {
            "scenes": [
                {
                    "timestamp": "0:00-0:15",
                    "description": "",
                    "visual_style": "",
                    "action": "",
                    "mood": ""
                }
            ],
            "total_scenes": 0
        }
        """
        
        result = self.client.analyze_media(video_path, prompt)
        
        if result['success']:
            try:
                parsed = json.loads(result['response'])
                return parsed.get('scenes', [])
            except:
                return []
        return []
    
    def detect_objects_and_people(self, video_path: str) -> Dict[str, Any]:
        """
        Detect objects, people, and actions in video
        """
        prompt = """
        Analyze this video and identify:
        
        1. People: Number of people, their actions, expressions
        2. Objects: Key objects and props
        3. Environment: Location type, setting
        4. Actions: Main activities and movements
        5. Text: Any visible text or signs
        
        Respond in JSON:
        {
            "people": {
                "count": 0,
                "descriptions": [],
                "main_actions": []
            },
            "objects": [],
            "environment": "",
            "actions": [],
            "text_detected": []
        }
        """
        
        result = self.client.analyze_media(video_path, prompt)
        
        if result['success']:
            try:
                return json.loads(result['response'])
            except:
                return {'raw_response': result['response']}
        return {}
    
    def analyze_mood_and_style(self, video_path: str) -> Dict[str, Any]:
        """
        Analyze mood, emotion, and visual style
        """
        prompt = """
        Analyze the mood and visual style of this video:
        
        1. Overall mood/emotion (e.g., happy, dramatic, calm, energetic)
        2. Color palette and grading
        3. Lighting style
        4. Camera work (static, handheld, smooth)
        5. Pacing (fast, slow, varied)
        6. Visual style category (cinematic, casual, professional, artistic)
        
        Respond in JSON:
        {
            "mood": "",
            "emotion_score": 0.0,
            "color_palette": [],
            "lighting": "",
            "camera_work": "",
            "pacing": "",
            "style_category": "",
            "recommended_effects": []
        }
        """
        
        result = self.client.analyze_media(video_path, prompt)
        
        if result['success']:
            try:
                return json.loads(result['response'])
            except:
                return {'raw_response': result['response']}
        return {}
    
    def assess_quality(self, video_path: str) -> Dict[str, Any]:
        """
        Assess technical quality and suggest improvements
        """
        prompt = """
        Assess the technical quality of this video:
        
        1. Resolution and sharpness
        2. Exposure and lighting
        3. Color accuracy
        4. Stability (shaky or stable)
        5. Audio quality (if present)
        6. Compression artifacts
        7. Overall quality score (0-10)
        
        Also suggest improvements:
        - What effects could enhance it?
        - What technical issues need fixing?
        - What's already good that should be preserved?
        
        Respond in JSON:
        {
            "quality_scores": {
                "resolution": 0.0,
                "exposure": 0.0,
                "color": 0.0,
                "stability": 0.0,
                "audio": 0.0,
                "overall": 0.0
            },
            "issues": [],
            "strengths": [],
            "improvement_suggestions": []
        }
        """
        
        result = self.client.analyze_media(video_path, prompt)
        
        if result['success']:
            try:
                return json.loads(result['response'])
            except:
                return {'raw_response': result['response']}
        return {}
    
    def _build_analysis_prompt(self, analysis_type: str, user_request: str) -> str:
        """Build appropriate prompt based on analysis type"""
        
        base_context = f"User wants to: {user_request}\n\n" if user_request else ""
        
        prompts = {
            "full": f"""
            {base_context}
            Provide a comprehensive analysis of this video:
            
            1. CONTENT ANALYSIS:
               - What's happening in the video?
               - Main subjects/objects
               - Setting and environment
               - Duration estimate
            
            2. VISUAL ANALYSIS:
               - Color palette and grading
               - Lighting quality and style
               - Composition and framing
               - Camera movement
            
            3. MOOD & STYLE:
               - Overall mood and emotion
               - Visual style (cinematic, casual, etc.)
               - Pacing and energy level
            
            4. TECHNICAL QUALITY:
               - Resolution and sharpness
               - Exposure and lighting quality
               - Stability
               - Audio quality (if present)
               - Overall quality score (0-10)
            
            5. KEY MOMENTS:
               - Important timestamps
               - Scene changes
               - Highlight moments
            
            6. EDITING RECOMMENDATIONS:
               - What effects would enhance this?
               - What should be cut or trimmed?
               - Suggested transitions
               - Music/audio recommendations
            
            Respond in JSON format with all sections.
            """,
            
            "scene_detection": """
            Detect and describe all distinct scenes in this video.
            For each scene provide timestamp, description, and visual characteristics.
            Respond in JSON with a 'scenes' array.
            """,
            
            "object_detection": """
            Identify all people, objects, and text visible in this video.
            Categorize them and note when they appear.
            Respond in JSON.
            """,
            
            "mood_analysis": """
            Analyze the mood, emotion, and visual style of this video.
            Include color palette, lighting, and recommended effects.
            Respond in JSON.
            """,
            
            "quality_check": """
            Assess the technical quality of this video.
            Rate resolution, exposure, stability, audio, and overall quality.
            Suggest improvements.
            Respond in JSON.
            """
        }
        
        return prompts.get(analysis_type, prompts["full"])
    
    def _parse_analysis_response(self, response: str, analysis_type: str) -> Dict[str, Any]:
        """Parse Gemini's response into structured format"""
        
        # Try to parse as JSON first
        try:
            # Clean response
            cleaned = response.strip()
            if cleaned.startswith('```json'):
                cleaned = cleaned[7:]
            if cleaned.startswith('```'):
                cleaned = cleaned[3:]
            if cleaned.endswith('```'):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            parsed = json.loads(cleaned)
            parsed['success'] = True
            return parsed
        except json.JSONDecodeError:
            # If not JSON, return structured text
            self.logger.warning("Response is not JSON, returning as text")
            return {
                'success': True,
                'analysis': response,
                'format': 'text'
            }
