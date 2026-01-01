"""
Media Handler
Validates and processes multiple media files for upload
"""

import os
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path


class MediaHandler:
    """
    Handles validation and processing of multiple media types
    Supports: video, audio, images
    """
    
    SUPPORTED_VIDEO_FORMATS = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv']
    SUPPORTED_AUDIO_FORMATS = ['.mp3', '.wav', '.aac', '.m4a', '.flac', '.ogg', '.wma']
    SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff']
    
    MAX_FILE_SIZE_MB = 2000  # 2GB
    
    def __init__(self):
        """Initialize media handler"""
        self.logger = logging.getLogger(__name__)
    
    def validate_media_file(self, file_path: str) -> Tuple[bool, Optional[str]]:
        """
        Validate a single media file
        
        Args:
            file_path: Path to media file
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        path = Path(file_path)
        
        # Check existence
        if not path.exists():
            return False, f"File does not exist: {file_path}"
        
        # Check if it's a file
        if not path.is_file():
            return False, f"Path is not a file: {file_path}"
        
        # Check extension
        ext = path.suffix.lower()
        all_formats = (
            self.SUPPORTED_VIDEO_FORMATS +
            self.SUPPORTED_AUDIO_FORMATS +
            self.SUPPORTED_IMAGE_FORMATS
        )
        
        if ext not in all_formats:
            return False, f"Unsupported format: {ext}"
        
        # Check file size
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > self.MAX_FILE_SIZE_MB:
            return False, f"File too large: {size_mb:.1f}MB (max: {self.MAX_FILE_SIZE_MB}MB)"
        
        # Check readability
        try:
            with open(file_path, 'rb') as f:
                f.read(1024)  # Try to read first 1KB
        except Exception as e:
            return False, f"Cannot read file: {e}"
        
        return True, None
    
    def validate_multiple_media(
        self, file_paths: List[str]
    ) -> Tuple[List[str], List[Dict[str, str]]]:
        """
        Validate multiple media files
        
        Args:
            file_paths: List of file paths to validate
        
        Returns:
            Tuple of (valid_files, errors)
            errors is a list of dicts with 'file' and 'error' keys
        """
        valid_files = []
        errors = []
        
        for file_path in file_paths:
            is_valid, error = self.validate_media_file(file_path)
            
            if is_valid:
                valid_files.append(file_path)
                self.logger.info(f"✓ Valid: {file_path}")
            else:
                errors.append({'file': file_path, 'error': error})
                self.logger.warning(f"✗ Invalid: {file_path} - {error}")
        
        return valid_files, errors
    
    def get_media_type(self, file_path: str) -> str:
        """Get media type from file extension"""
        ext = Path(file_path).suffix.lower()
        
        if ext in self.SUPPORTED_VIDEO_FORMATS:
            return 'video'
        elif ext in self.SUPPORTED_AUDIO_FORMATS:
            return 'audio'
        elif ext in self.SUPPORTED_IMAGE_FORMATS:
            return 'image'
        else:
            return 'unknown'
    
    def group_media_by_type(
        self, file_paths: List[str]
    ) -> Dict[str, List[str]]:
        """
        Group media files by type
        
        Args:
            file_paths: List of file paths
        
        Returns:
            Dict with keys 'video', 'audio', 'image' mapping to lists of files
        """
        grouped = {
            'video': [],
            'audio': [],
            'image': []
        }
        
        for file_path in file_paths:
            media_type = self.get_media_type(file_path)
            if media_type in grouped:
                grouped[media_type].append(file_path)
        
        return grouped
    
    def get_media_info(self, file_path: str) -> Dict:
        """
        Get basic information about a media file
        
        Args:
            file_path: Path to media file
        
        Returns:
            Dictionary with media information
        """
        path = Path(file_path)
        
        info = {
            'path': str(file_path),
            'filename': path.name,
            'extension': path.suffix.lower(),
            'type': self.get_media_type(file_path),
            'size_mb': path.stat().st_size / (1024 * 1024),
            'exists': path.exists(),
            'is_valid': False
        }
        
        is_valid, error = self.validate_media_file(file_path)
        info['is_valid'] = is_valid
        if error:
            info['error'] = error
        
        return info
    
    def get_batch_info(self, file_paths: List[str]) -> Dict:
        """
        Get summary information for multiple media files
        
        Args:
            file_paths: List of file paths
        
        Returns:
            Summary dictionary
        """
        valid_files, errors = self.validate_multiple_media(file_paths)
        grouped = self.group_media_by_type(valid_files)
        
        total_size = sum(
            Path(f).stat().st_size / (1024 * 1024)
            for f in valid_files
        )
        
        return {
            'total_files': len(file_paths),
            'valid_files': len(valid_files),
            'invalid_files': len(errors),
            'errors': errors,
            'by_type': {
                'videos': len(grouped['video']),
                'audio': len(grouped['audio']),
                'images': len(grouped['image'])
            },
            'total_size_mb': round(total_size, 2),
            'files': [self.get_media_info(f) for f in valid_files]
        }
    
    def prepare_for_upload(
        self, file_paths: List[str]
    ) -> Tuple[List[str], Dict]:
        """
        Prepare and validate files for upload to Gemini
        
        Args:
            file_paths: List of file paths
        
        Returns:
            Tuple of (valid_files, summary)
        """
        self.logger.info(f"Preparing {len(file_paths)} files for upload...")
        
        valid_files, errors = self.validate_multiple_media(file_paths)
        
        if not valid_files:
            raise ValueError("No valid media files to upload")
        
        summary = self.get_batch_info(file_paths)
        
        self.logger.info(
            f"Prepared {len(valid_files)} valid files "
            f"({summary['total_size_mb']}MB total)"
        )
        
        return valid_files, summary
