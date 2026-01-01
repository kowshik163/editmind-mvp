"""
Conversation Handler Module
Manages conversation context and user interaction
"""

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime


class ConversationHandler:
    """
    Handles conversation management, context tracking, and user interaction
    """
    
    def __init__(self, max_history: int = 50):
        """
        Initialize conversation handler
        
        Args:
            max_history: Maximum number of conversation turns to keep
        """
        self.logger = logging.getLogger(__name__)
        self.history = []
        self.max_history = max_history
        self.session_id = self._generate_session_id()
        self.metadata = {
            "started_at": datetime.now().isoformat(),
            "total_turns": 0
        }
        self.logger.info(f"ConversationHandler initialized (session: {self.session_id})")
    
    def _generate_session_id(self) -> str:
        """Generate unique session ID"""
        return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """
        Add a message to conversation history
        
        Args:
            role: 'user' or 'assistant'
            content: Message content
            metadata: Optional metadata (video path, plan, etc.)
        """
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        self.history.append(message)
        self.metadata["total_turns"] += 1
        
        # Trim history if needed
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        
        self.logger.debug(f"Added {role} message to conversation")
    
    def get_history(self, last_n: Optional[int] = None) -> List[Dict]:
        """
        Get conversation history
        
        Args:
            last_n: If specified, return only last N messages
        
        Returns:
            List of conversation messages
        """
        if last_n:
            return self.history[-last_n:]
        return self.history
    
    def get_context_for_prompt(self, include_last_n: int = 5) -> str:
        """
        Get formatted context for LLM prompting
        
        Args:
            include_last_n: Number of recent messages to include
        
        Returns:
            Formatted conversation context string
        """
        recent_messages = self.get_history(last_n=include_last_n)
        
        context_parts = []
        for msg in recent_messages:
            role = msg['role'].upper()
            content = msg['content']
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    def get_last_user_message(self) -> Optional[Dict]:
        """Get the last user message"""
        for msg in reversed(self.history):
            if msg['role'] == 'user':
                return msg
        return None
    
    def get_last_assistant_message(self) -> Optional[Dict]:
        """Get the last assistant message"""
        for msg in reversed(self.history):
            if msg['role'] == 'assistant':
                return msg
        return None
    
    def extract_video_references(self) -> List[str]:
        """
        Extract all video file paths mentioned in conversation
        
        Returns:
            List of video paths
        """
        video_paths = []
        for msg in self.history:
            if 'video' in msg.get('metadata', {}):
                video_path = msg['metadata']['video']
                if video_path and video_path not in video_paths:
                    video_paths.append(video_path)
        
        return video_paths
    
    def get_current_video(self) -> Optional[str]:
        """Get the most recently mentioned video"""
        videos = self.extract_video_references()
        return videos[-1] if videos else None
    
    def clear_history(self):
        """Clear conversation history"""
        self.history = []
        self.metadata["total_turns"] = 0
        self.logger.info("Conversation history cleared")
    
    def format_response(self, content: str, plan: Optional[Dict] = None, 
                       result: Optional[Dict] = None) -> str:
        """
        Format a response message for the user
        
        Args:
            content: Main response content
            plan: Optional editing plan
            result: Optional execution result
        
        Returns:
            Formatted response string
        """
        response_parts = [content]
        
        if plan:
            response_parts.append("\n**Plan:**")
            if 'operations' in plan:
                for i, op in enumerate(plan['operations'], 1):
                    response_parts.append(f"{i}. {op.get('tool', 'unknown')}")
        
        if result:
            if result.get('success'):
                response_parts.append("\n✓ Edit completed successfully!")
                if result.get('output_path'):
                    response_parts.append(f"Output: {result['output_path']}")
            else:
                response_parts.append("\n✗ Edit failed")
                if result.get('errors'):
                    response_parts.append(f"Errors: {', '.join(result['errors'])}")
        
        return "\n".join(response_parts)
    
    def create_user_prompt(self, content: str, video_path: Optional[str] = None) -> Dict:
        """
        Create a structured user prompt
        
        Args:
            content: User's message
            video_path: Optional video file path
        
        Returns:
            Structured prompt dictionary
        """
        return {
            "content": content,
            "video_path": video_path,
            "context": self.get_context_for_prompt(),
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat()
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get conversation statistics"""
        user_messages = sum(1 for m in self.history if m['role'] == 'user')
        assistant_messages = sum(1 for m in self.history if m['role'] == 'assistant')
        
        return {
            "session_id": self.session_id,
            "total_messages": len(self.history),
            "user_messages": user_messages,
            "assistant_messages": assistant_messages,
            "started_at": self.metadata["started_at"],
            "videos_referenced": len(self.extract_video_references())
        }
    
    def export_conversation(self) -> Dict[str, Any]:
        """
        Export full conversation for saving/analysis
        
        Returns:
            Complete conversation data
        """
        return {
            "session_id": self.session_id,
            "metadata": self.metadata,
            "history": self.history,
            "statistics": self.get_statistics()
        }
    
    def import_conversation(self, data: Dict[str, Any]):
        """
        Import a previously exported conversation
        
        Args:
            data: Exported conversation data
        """
        self.session_id = data.get("session_id", self._generate_session_id())
        self.metadata = data.get("metadata", self.metadata)
        self.history = data.get("history", [])
        self.logger.info(f"Imported conversation (session: {self.session_id})")
