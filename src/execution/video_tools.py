"""
Video Tools
Core video manipulation functions that implement the tool operations
"""

import os
import logging
import subprocess
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import cv2
import numpy as np

try:
    import moviepy.editor as mpy
    from moviepy.editor import VideoFileClip, AudioFileClip, ImageClip, CompositeVideoClip, concatenate_videoclips
    HAS_MOVIEPY = True
except ImportError:
    HAS_MOVIEPY = False
    mpy = None

logger = logging.getLogger(__name__)


class VideoTools:
    """
    Core video manipulation tools that execute the actual editing operations
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize video tools
        
        Args:
            config: Configuration dictionary
        """
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        self.temp_dir = self.config.get('temp_dir', './temp')
        self.output_dir = self.config.get('output_dir', './output')
        
        # Create directories
        Path(self.temp_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        if not HAS_MOVIEPY:
            self.logger.warning("MoviePy not available, some features may be limited")
        
        self.logger.info("VideoTools initialized")
    
    def cut_video(
        self,
        video_path: str,
        start_time: float,
        end_time: float,
        output_path: Optional[str] = None,
        preserve_audio: bool = True
    ) -> Dict[str, Any]:
        """
        Cut/trim video at specified timestamps
        
        Args:
            video_path: Input video path
            start_time: Start time in seconds
            end_time: End time in seconds
            output_path: Output path (auto-generated if None)
            preserve_audio: Keep audio track
        
        Returns:
            Result dictionary
        """
        self.logger.info(f"Cutting video: {start_time}s to {end_time}s")
        
        try:
            if not HAS_MOVIEPY:
                raise RuntimeError("MoviePy required for video cutting")
            
            # Generate output path if not provided
            if not output_path:
                name = Path(video_path).stem
                output_path = str(Path(self.output_dir) / f"{name}_cut.mp4")
            
            # Load and cut video
            video = VideoFileClip(video_path)
            cut_video = video.subclip(start_time, end_time)
            
            # Write output
            cut_video.write_videofile(
                output_path,
                codec='libx264',
                audio=preserve_audio,
                logger=None
            )
            
            # Get info
            duration = end_time - start_time
            size_mb = Path(output_path).stat().st_size / (1024 * 1024)
            
            # Cleanup
            video.close()
            cut_video.close()
            
            return {
                'success': True,
                'output_path': output_path,
                'duration': duration,
                'size_mb': round(size_mb, 2)
            }
            
        except Exception as e:
            self.logger.error(f"Video cutting failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def merge_videos(
        self,
        video_paths: List[str],
        output_path: Optional[str] = None,
        transition: str = 'none',
        transition_duration: float = 0.5
    ) -> Dict[str, Any]:
        """
        Merge multiple videos sequentially
        
        Args:
            video_paths: List of video paths to merge
            output_path: Output path
            transition: Transition type
            transition_duration: Transition duration in seconds
        
        Returns:
            Result dictionary
        """
        self.logger.info(f"Merging {len(video_paths)} videos")
        
        try:
            if not HAS_MOVIEPY:
                raise RuntimeError("MoviePy required for video merging")
            
            if not output_path:
                output_path = str(Path(self.output_dir) / "merged_video.mp4")
            
            # Load all videos
            clips = [VideoFileClip(path) for path in video_paths]
            
            # Apply transitions if needed
            if transition == 'fade' or transition == 'crossfade':
                from moviepy.video.fx.all import fadein, fadeout
                processed_clips = []
                for i, clip in enumerate(clips):
                    if i > 0:
                        clip = clip.fx(fadein, transition_duration)
                    if i < len(clips) - 1:
                        clip = clip.fx(fadeout, transition_duration)
                    processed_clips.append(clip)
                clips = processed_clips
            
            # Concatenate
            final_video = concatenate_videoclips(clips, method='compose')
            
            # Write output
            final_video.write_videofile(
                output_path,
                codec='libx264',
                logger=None
            )
            
            # Get info
            total_duration = sum(c.duration for c in clips)
            size_mb = Path(output_path).stat().st_size / (1024 * 1024)
            
            # Cleanup
            for clip in clips:
                clip.close()
            final_video.close()
            
            return {
                'success': True,
                'output_path': output_path,
                'total_duration': round(total_duration, 2),
                'clips_merged': len(video_paths),
                'size_mb': round(size_mb, 2)
            }
            
        except Exception as e:
            self.logger.error(f"Video merging failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def add_audio(
        self,
        video_path: str,
        audio_path: str,
        output_path: Optional[str] = None,
        mode: str = 'replace',
        volume: float = 1.0,
        start_offset: float = 0.0
    ) -> Dict[str, Any]:
        """
        Add or replace audio in video
        
        Args:
            video_path: Input video path
            audio_path: Audio file path
            output_path: Output path
            mode: 'replace', 'mix', or 'overlay'
            volume: Audio volume multiplier
            start_offset: Audio start offset in seconds
        
        Returns:
            Result dictionary
        """
        self.logger.info(f"Adding audio to video (mode: {mode})")
        
        try:
            if not HAS_MOVIEPY:
                raise RuntimeError("MoviePy required for audio operations")
            
            if not output_path:
                name = Path(video_path).stem
                output_path = str(Path(self.output_dir) / f"{name}_with_audio.mp4")
            
            # Load video and audio
            video = VideoFileClip(video_path)
            audio = AudioFileClip(audio_path)
            
            # Adjust audio volume
            if volume != 1.0:
                audio = audio.volumex(volume)
            
            # Apply start offset
            if start_offset > 0:
                audio = audio.set_start(start_offset)
            
            # Handle audio mode
            if mode == 'replace':
                final_video = video.set_audio(audio)
            elif mode == 'mix' and video.audio is not None:
                from moviepy.audio.AudioClip import CompositeAudioClip
                mixed_audio = CompositeAudioClip([video.audio, audio])
                final_video = video.set_audio(mixed_audio)
            else:
                final_video = video.set_audio(audio)
            
            # Write output
            final_video.write_videofile(
                output_path,
                codec='libx264',
                logger=None
            )
            
            # Cleanup
            video.close()
            audio.close()
            final_video.close()
            
            return {
                'success': True,
                'output_path': output_path,
                'audio_duration': audio.duration
            }
            
        except Exception as e:
            self.logger.error(f"Adding audio failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def add_text(
        self,
        video_path: str,
        text: str,
        start_time: float,
        duration: float,
        output_path: Optional[str] = None,
        position: str = 'center',
        font_size: int = 48,
        color: str = 'white'
    ) -> Dict[str, Any]:
        """
        Add text overlay to video
        
        Args:
            video_path: Input video path
            text: Text content
            start_time: When text appears
            duration: How long text is visible
            output_path: Output path
            position: Text position
            font_size: Font size
            color: Text color
        
        Returns:
            Result dictionary
        """
        self.logger.info(f"Adding text overlay: '{text}'")
        
        try:
            if not HAS_MOVIEPY:
                raise RuntimeError("MoviePy required for text overlay")
            
            if not output_path:
                name = Path(video_path).stem
                output_path = str(Path(self.output_dir) / f"{name}_with_text.mp4")
            
            from moviepy.video.VideoClip import TextClip
            
            # Load video
            video = VideoFileClip(video_path)
            
            # Create text clip
            txt_clip = TextClip(
                text,
                fontsize=font_size,
                color=color,
                method='caption',
                size=(video.w * 0.8, None)
            )
            
            # Set timing
            txt_clip = txt_clip.set_start(start_time).set_duration(duration)
            
            # Set position
            position_map = {
                'center': 'center',
                'top': ('center', 'top'),
                'bottom': ('center', 'bottom'),
                'top-left': ('left', 'top'),
                'top-right': ('right', 'top'),
                'bottom-left': ('left', 'bottom'),
                'bottom-right': ('right', 'bottom')
            }
            txt_clip = txt_clip.set_position(position_map.get(position, 'center'))
            
            # Composite
            final_video = CompositeVideoClip([video, txt_clip])
            
            # Write output
            final_video.write_videofile(
                output_path,
                codec='libx264',
                logger=None
            )
            
            # Cleanup
            video.close()
            txt_clip.close()
            final_video.close()
            
            return {
                'success': True,
                'output_path': output_path
            }
            
        except Exception as e:
            self.logger.error(f"Adding text failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_video_info(self, video_path: str) -> Dict[str, Any]:
        """
        Extract video metadata and information
        
        Args:
            video_path: Path to video file
        
        Returns:
            Video information dictionary
        """
        try:
            if HAS_MOVIEPY:
                video = VideoFileClip(video_path)
                info = {
                    'success': True,
                    'duration': video.duration,
                    'resolution': f"{video.w}x{video.h}",
                    'fps': video.fps,
                    'has_audio': video.audio is not None,
                    'file_size_mb': round(Path(video_path).stat().st_size / (1024 * 1024), 2)
                }
                video.close()
                return info
            else:
                # Fallback to file info only
                return {
                    'success': True,
                    'file_size_mb': round(Path(video_path).stat().st_size / (1024 * 1024), 2)
                }
                
        except Exception as e:
            self.logger.error(f"Getting video info failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def compress_video(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        quality: str = 'medium',
        crf: int = 23
    ) -> Dict[str, Any]:
        """
        Compress video to reduce file size
        
        Args:
            video_path: Input video path
            output_path: Output path
            quality: Quality preset
            crf: Constant Rate Factor (0-51, lower = better quality)
        
        Returns:
            Result dictionary
        """
        self.logger.info(f"Compressing video (quality: {quality}, crf: {crf})")
        
        try:
            if not output_path:
                name = Path(video_path).stem
                output_path = str(Path(self.output_dir) / f"{name}_compressed.mp4")
            
            # Get original size
            original_size = Path(video_path).stat().st_size / (1024 * 1024)
            
            if HAS_MOVIEPY:
                video = VideoFileClip(video_path)
                video.write_videofile(
                    output_path,
                    codec='libx264',
                    bitrate=f"{crf}",
                    logger=None
                )
                video.close()
            else:
                # Fallback to ffmpeg command
                cmd = [
                    'ffmpeg', '-i', video_path,
                    '-c:v', 'libx264', '-crf', str(crf),
                    '-c:a', 'aac', '-b:a', '128k',
                    '-y', output_path
                ]
                subprocess.run(cmd, check=True, capture_output=True)
            
            # Get compressed size
            compressed_size = Path(output_path).stat().st_size / (1024 * 1024)
            compression_ratio = (1 - compressed_size / original_size) * 100
            
            return {
                'success': True,
                'output_path': output_path,
                'original_size_mb': round(original_size, 2),
                'compressed_size_mb': round(compressed_size, 2),
                'compression_ratio': round(compression_ratio, 1)
            }
            
        except Exception as e:
            self.logger.error(f"Video compression failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
