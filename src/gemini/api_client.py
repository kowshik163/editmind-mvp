"""
Gemini API Client
Unified client for comprehensive media analysis, plan generation, and code generation in a single request
"""

import os
import logging
import time
import json
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import google.generativeai as genai


class GeminiClient:
    """
    Unified Gemini API client that handles:
    - Multiple media uploads (video, audio, images)
    - Comprehensive analysis in single request
    - Professional editing plan generation
    - Custom VFX code generation for missing tools
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Gemini API client
        
        Args:
            config: Configuration dictionary with API settings
        """
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        # Get API key from environment
        api_key = os.getenv(config.get('api_key_env', 'GEMINI_API_KEY'))
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        
        # Initialize unified model for multimodal requests
        self.model_name = config.get('model', 'gemini-2.0-flash-exp')
        self.model = genai.GenerativeModel(
            self.model_name,
            generation_config={
                'temperature': config.get('temperature', 0.7),
                'max_output_tokens': config.get('max_tokens', 8192),
            }
        )
        
        # Uploaded files cache
        self.uploaded_files = {}
        
        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 1.0  # seconds between requests
        
        self.logger.info(f"GeminiClient initialized with model: {self.model_name}")
    
    def _rate_limit(self):
        """Implement simple rate limiting"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self.last_request_time = time.time()
    
    def upload_file(self, file_path: str, mime_type: Optional[str] = None) -> Any:
        """
        Upload a file to Gemini for processing
        
        Args:
            file_path: Path to the file
            mime_type: MIME type (auto-detected if not provided)
        
        Returns:
            Uploaded file object
        """
        self.logger.info(f"Uploading file to Gemini: {file_path}")
        
        try:
            # Auto-detect mime type if not provided
            if not mime_type:
                mime_type = self._detect_mime_type(file_path)
            
            # Upload file
            uploaded_file = genai.upload_file(path=file_path, mime_type=mime_type)
            
            # Wait for processing
            while uploaded_file.state.name == "PROCESSING":
                time.sleep(1)
                uploaded_file = genai.get_file(uploaded_file.name)
            
            if uploaded_file.state.name == "FAILED":
                raise ValueError(f"File processing failed: {uploaded_file.state.name}")
            
            self.logger.info(f"File uploaded successfully: {uploaded_file.name}")
            return uploaded_file
            
        except Exception as e:
            self.logger.error(f"Failed to upload file: {e}")
            raise
    
    def _detect_mime_type(self, file_path: str) -> str:
        """Detect MIME type from file extension"""
        ext = Path(file_path).suffix.lower()
        
        mime_types = {
            '.mp4': 'video/mp4',
            '.avi': 'video/x-msvideo',
            '.mov': 'video/quicktime',
            '.mkv': 'video/x-matroska',
            '.webm': 'video/webm',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp',
            '.mp3': 'audio/mpeg',
            '.wav': 'audio/wav',
            '.aac': 'audio/aac',
        }
        
        return mime_types.get(ext, 'application/octet-stream')
    
    def analyze_media(
        self,
        file_path: str,
        prompt: str,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze media file (video, image, audio) with Gemini Vision
        
        Args:
            file_path: Path to media file
            prompt: Analysis prompt
            context: Optional context for analysis
        
        Returns:
            Analysis results
        """
        self._rate_limit()
        self.logger.info(f"Analyzing media: {file_path}")
        
        try:
            # Upload file
            uploaded_file = self.upload_file(file_path)
            
            # Build prompt
            full_prompt = prompt
            if context:
                full_prompt = f"{context}\n\n{prompt}"
            
            # Generate response
            response = self.vision_model.generate_content(
                [full_prompt, uploaded_file],
                generation_config=self.generation_config
            )
            
            # Clean up uploaded file
            genai.delete_file(uploaded_file.name)
            
            return {
                'success': True,
                'response': response.text,
                'file_path': file_path,
                'prompt_tokens': response.usage_metadata.prompt_token_count if hasattr(response, 'usage_metadata') else 0,
                'response_tokens': response.usage_metadata.candidates_token_count if hasattr(response, 'usage_metadata') else 0
            }
            
        except Exception as e:
            self.logger.error(f"Media analysis failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'file_path': file_path
            }
    
    def analyze_multiple_media(
        self,
        file_paths: List[str],
        prompt: str,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze multiple media files together for comprehensive understanding
        
        Args:
            file_paths: List of media file paths
            prompt: Analysis prompt
            context: Optional context
        
        Returns:
            Combined analysis results
        """
        self._rate_limit()
        self.logger.info(f"Analyzing {len(file_paths)} media files together")
        
        try:
            # Upload all files
            uploaded_files = []
            for file_path in file_paths:
                uploaded_file = self.upload_file(file_path)
                uploaded_files.append(uploaded_file)
            
            # Build content list
            content = []
            if context:
                content.append(f"Context: {context}\n")
            content.append(prompt)
            content.extend(uploaded_files)
            
            # Generate response
            response = self.vision_model.generate_content(
                content,
                generation_config=self.generation_config
            )
            
            # Clean up
            for uploaded_file in uploaded_files:
                genai.delete_file(uploaded_file.name)
            
            return {
                'success': True,
                'response': response.text,
                'files_analyzed': len(file_paths),
                'file_paths': file_paths,
                'prompt_tokens': response.usage_metadata.prompt_token_count if hasattr(response, 'usage_metadata') else 0,
                'response_tokens': response.usage_metadata.candidates_token_count if hasattr(response, 'usage_metadata') else 0
            }
            
        except Exception as e:
            self.logger.error(f"Multiple media analysis failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'files_analyzed': len(file_paths)
            }
    
    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate text response from Gemini
        
        Args:
            prompt: Text prompt
            system_instruction: Optional system instruction
        
        Returns:
            Generated text response
        """
        self._rate_limit()
        
        try:
            if system_instruction:
                model = genai.GenerativeModel(
                    self.model_name,
                    system_instruction=system_instruction
                )
            else:
                model = self.text_model
            
            response = model.generate_content(
                prompt,
                generation_config=self.generation_config
            )
            
            return {
                'success': True,
                'response': response.text,
                'prompt_tokens': response.usage_metadata.prompt_token_count if hasattr(response, 'usage_metadata') else 0,
                'response_tokens': response.usage_metadata.candidates_token_count if hasattr(response, 'usage_metadata') else 0
            }
            
        except Exception as e:
            self.logger.error(f"Text generation failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def generate_json_response(
        self,
        prompt: str,
        schema: Optional[Dict] = None,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate structured JSON response
        
        Args:
            prompt: Prompt for JSON generation
            schema: Optional JSON schema
            context: Optional context
        
        Returns:
            Parsed JSON response
        """
        import json
        
        # Build prompt with JSON instruction
        json_prompt = f"{context}\n\n" if context else ""
        json_prompt += prompt
        json_prompt += "\n\nRespond with valid JSON only. No markdown, no explanation."
        
        if schema:
            json_prompt += f"\n\nFollow this schema:\n{json.dumps(schema, indent=2)}"
        
        result = self.generate_text(json_prompt)
        
        if result['success']:
            try:
                # Extract JSON from response
                response_text = result['response'].strip()
                
                # Remove markdown code blocks if present
                if response_text.startswith('```'):
                    lines = response_text.split('\n')
                    response_text = '\n'.join(lines[1:-1])
                if response_text.startswith('json'):
                    response_text = response_text[4:].strip()
                
                parsed = json.loads(response_text)
                result['parsed_json'] = parsed
                result['raw_response'] = result['response']
                result['response'] = parsed
            except json.JSONDecodeError as e:
                self.logger.error(f"Failed to parse JSON: {e}")
                result['success'] = False
                result['error'] = f"Invalid JSON response: {e}"
        
        return result
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        try:
            return self.model.count_tokens(text).total_tokens
        except Exception as e:
            self.logger.warning(f"Token counting failed: {e}")
            return len(text) // 4  # Rough estimate
    
    def comprehensive_media_analysis(
        self,
        media_paths: List[str],
        user_request: str,
        available_tools: List[str],
        memory_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        UNIFIED COMPREHENSIVE REQUEST:
        Analyzes all media, generates editing plan, and creates custom code - ALL IN ONE API CALL
        
        Args:
            media_paths: List of paths to media files (video, audio, images)
            user_request: User's editing request
            available_tools: List of available tool names
            memory_context: Context from previous successful edits
        
        Returns:
            Complete package: analysis + plan + code
        """
        self._rate_limit()
        self.logger.info(f"Starting comprehensive analysis for {len(media_paths)} media files")
        
        try:
            # Upload all media files
            uploaded_files = []
            media_info = []
            
            for media_path in media_paths:
                self.logger.info(f"Uploading: {media_path}")
                uploaded_file = self.upload_file(media_path)
                uploaded_files.append(uploaded_file)
                
                media_info.append({
                    'path': media_path,
                    'name': Path(media_path).name,
                    'type': self._get_media_type(media_path),
                    'mime_type': self._detect_mime_type(media_path)
                })
            
            # Build comprehensive prompt
            prompt = self._build_comprehensive_prompt(
                user_request=user_request,
                media_info=media_info,
                available_tools=available_tools,
                memory_context=memory_context
            )
            
            # Prepare content
            content = [prompt] + uploaded_files
            
            # Make single comprehensive API call
            self.logger.info("Making comprehensive API request to Gemini...")
            response = self.model.generate_content(
                content,
                generation_config=self.generation_config
            )
            
            # Clean up uploaded files
            for uploaded_file in uploaded_files:
                try:
                    genai.delete_file(uploaded_file.name)
                except Exception as e:
                    self.logger.warning(f"Failed to delete file: {e}")
            
            # Parse response
            response_text = response.text
            result = self._parse_comprehensive_response(response_text)
            
            result['success'] = True
            result['media_files'] = media_info
            result['user_request'] = user_request
            result['raw_response'] = response_text
            
            if hasattr(response, 'usage_metadata'):
                result['token_usage'] = {
                    'prompt_tokens': response.usage_metadata.prompt_token_count,
                    'response_tokens': response.usage_metadata.candidates_token_count,
                    'total_tokens': response.usage_metadata.total_token_count
                }
            
            self.logger.info("Comprehensive analysis completed successfully")
            return result
            
        except Exception as e:
            self.logger.error(f"Comprehensive analysis failed: {e}", exc_info=True)
            return {
                'success': False,
                'error': str(e),
                'media_files': media_info if 'media_info' in locals() else [],
                'user_request': user_request
            }
    
    def _get_media_type(self, file_path: str) -> str:
        """Determine media type from file extension"""
        ext = Path(file_path).suffix.lower()
        
        if ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
            return 'video'
        elif ext in ['.mp3', '.wav', '.aac', '.m4a', '.flac']:
            return 'audio'
        elif ext in ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp']:
            return 'image'
        else:
            return 'unknown'
    
    def _build_comprehensive_prompt(
        self,
        user_request: str,
        media_info: List[Dict],
        available_tools: List[str],
        memory_context: Optional[str]
    ) -> str:
        """Build the comprehensive analysis prompt"""
        
        prompt = f"""You are an expert video editor and AI assistant analyzing media for professional editing.

# TASK
Analyze all provided media files and create a COMPREHENSIVE, PROFESSIONAL editing plan for this request:
"{user_request}"

# MEDIA FILES PROVIDED
"""
        for i, media in enumerate(media_info, 1):
            prompt += f"{i}. {media['name']} ({media['type']})\n"
        
        prompt += f"""
# YOUR COMPREHENSIVE RESPONSE MUST INCLUDE

## 1. MEDIA ANALYSIS
For EACH media file, provide detailed analysis:
- **Content Description**: What's in the media (scenes, subjects, objects, actions)
- **Technical Details**: Duration/length, quality, resolution, audio characteristics
- **Mood & Style**: Overall feel, color palette, pacing, tone
- **Key Moments**: Important timestamps or sections (for video/audio)
- **Editing Potential**: What works well, what needs improvement

## 2. PROFESSIONAL EDITING PLAN
Create a detailed, executable editing plan:
- **Timeline**: Step-by-step operations with timestamps
- **Tools Used**: Which tools from available tools to use
- **Parameters**: Exact parameters for each tool call
- **Sequence**: Order of operations with dependencies
- **Estimated Duration**: Processing time estimate

Available tools: {', '.join(available_tools)}

## 3. CUSTOM VFX CODE
For any effects or operations NOT covered by available tools, provide:
- **Python code** using OpenCV, MoviePy, or NumPy
- **Function signature** with clear parameters
- **Usage example** showing how to call it
- **Dependencies** required
- **Performance notes**

"""
        
        if memory_context:
            prompt += f"""
# CONTEXT FROM SIMILAR PAST EDITS
Learn from these successful edits with similar requests:
{memory_context}

"""
        
        prompt += """
# OUTPUT FORMAT
Respond with a JSON structure (valid JSON only):

```json
{
  "analysis": {
    "media_files": [
      {
        "filename": "...",
        "type": "video|audio|image",
        "content": "detailed description",
        "duration_seconds": 0.0,
        "key_moments": [{"time": 0.0, "description": "..."}],
        "mood": "...",
        "quality_score": 0.0,
        "technical_details": {...}
      }
    ],
    "overall_assessment": "..."
  },
  
  "editing_plan": {
    "objective": "clear goal based on user request",
    "style": "editing style to achieve",
    "operations": [
      {
        "step": 1,
        "tool": "tool_name",
        "description": "what this does",
        "parameters": {
          "param1": "value1",
          "param2": "value2"
        },
        "input_file": "which media file",
        "output_file": "output path",
        "estimated_time_seconds": 0.0
      }
    ],
    "total_estimated_time": 0.0,
    "complexity": "low|medium|high"
  },
  
  "custom_code": {
    "needed": true,
    "functions": [
      {
        "name": "function_name",
        "description": "what it does",
        "language": "python",
        "code": "complete Python code...",
        "dependencies": ["package1", "package2"],
        "usage_example": "how to call it",
        "performance_notes": "optimization tips"
      }
    ]
  },
  
  "recommendations": {
    "improvements": ["suggestion 1", "suggestion 2"],
    "alternatives": ["alternative approach 1"],
    "warnings": ["potential issue 1"]
  }
}
```

IMPORTANT:
- Provide VALID JSON only
- Be specific with timestamps and parameters
- Include ALL details needed for execution
- Custom code must be production-ready
- Consider audio/video sync for multi-media
- Optimize for quality and performance
"""
        
        return prompt
    
    def _parse_comprehensive_response(self, response_text: str) -> Dict[str, Any]:
        """Parse the comprehensive JSON response from Gemini"""
        
        try:
            # Remove markdown code blocks if present
            text = response_text.strip()
            
            if '```json' in text:
                start = text.find('```json') + 7
                end = text.find('```', start)
                text = text[start:end].strip()
            elif '```' in text:
                start = text.find('```') + 3
                end = text.find('```', start)
                text = text[start:end].strip()
            
            # Parse JSON
            parsed = json.loads(text)
            
            return {
                'analysis': parsed.get('analysis', {}),
                'editing_plan': parsed.get('editing_plan', {}),
                'custom_code': parsed.get('custom_code', {}),
                'recommendations': parsed.get('recommendations', {}),
                'parsed': True
            }
            
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse JSON response: {e}")
            self.logger.debug(f"Response text: {response_text[:500]}...")
            
            # Return fallback structure
            return {
                'analysis': {'error': 'Failed to parse response'},
                'editing_plan': {'operations': []},
                'custom_code': {'needed': False, 'functions': []},
                'recommendations': {},
                'parsed': False,
                'parse_error': str(e),
                'raw_text': response_text[:1000]
            }

        except Exception as e:
            self.logger.warning(f"Token counting failed: {e}")
            # Rough estimation
            return len(text) // 4
