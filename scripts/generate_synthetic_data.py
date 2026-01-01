"""
Generate Synthetic Training Data
Creates video editing examples programmatically for training
"""

import os
import json
import random
from pathlib import Path
import numpy as np
from moviepy.editor import (
    VideoClip, ColorClip, TextClip, CompositeVideoClip,
    concatenate_videoclips, vfx
)
from typing import List, Dict

class SyntheticDataGenerator:
    """Generate synthetic video editing training data"""
    
    def __init__(self, output_dir: str = "./data/datasets/synthetic"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Synthetic video configurations
        self.resolutions = [(1920, 1080), (1280, 720), (640, 480)]
        self.durations = [5, 10, 15, 20, 30]
        self.colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 128, 128), (255, 128, 0)
        ]
        
        # Effect parameters
        self.effects = ['fadein', 'fadeout', 'speedx', 'resize']
        self.text_positions = ['top', 'center', 'bottom']
        
    def generate_color_clip(self, duration: int, color: tuple, size: tuple) -> ColorClip:
        """Generate a solid color video clip"""
        return ColorClip(size=size, color=color, duration=duration)
    
    def generate_gradient_clip(self, duration: int, size: tuple) -> VideoClip:
        """Generate a gradient video clip"""
        def make_frame(t):
            # Animated gradient
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            shift = int((t / duration) * 255)
            for i in range(size[1]):
                color_value = (i * 255 // size[1] + shift) % 255
                frame[i, :] = [color_value, 128, 255 - color_value]
            return frame
        
        return VideoClip(make_frame, duration=duration)
    
    def generate_text_overlay_example(self, video_id: int) -> Dict:
        """Generate video with text overlay example"""
        print(f"Generating text overlay example {video_id}...")
        
        # Base video
        duration = random.choice(self.durations)
        size = random.choice(self.resolutions)
        color = random.choice(self.colors)
        
        base_clip = self.generate_color_clip(duration, color, size)
        
        # Add text
        text = f"Sample Text {video_id}"
        position = random.choice(self.text_positions)
        
        try:
            txt_clip = TextClip(
                text,
                fontsize=70,
                color='white',
                font='Arial',
                size=size
            ).set_duration(duration)
            
            if position == 'top':
                txt_clip = txt_clip.set_position(('center', 50))
            elif position == 'center':
                txt_clip = txt_clip.set_position('center')
            else:
                txt_clip = txt_clip.set_position(('center', size[1] - 100))
            
            final_clip = CompositeVideoClip([base_clip, txt_clip])
        except:
            # Fallback if TextClip fails
            final_clip = base_clip
        
        # Save video
        output_path = self.output_dir / f"text_overlay_{video_id}.mp4"
        final_clip.write_videofile(str(output_path), fps=24, verbose=False, logger=None)
        
        # Generate training label
        label = {
            "video_id": f"text_overlay_{video_id}",
            "prompt": f"Add text '{text}' at {position} position",
            "operations": [
                {
                    "type": "add_text",
                    "parameters": {
                        "text": text,
                        "position": position,
                        "start_time": 0,
                        "end_time": duration
                    }
                }
            ],
            "metadata": {
                "duration": duration,
                "resolution": f"{size[0]}x{size[1]}",
                "synthetic": True
            }
        }
        
        return label
    
    def generate_cut_example(self, video_id: int) -> Dict:
        """Generate video cutting example"""
        print(f"Generating cut example {video_id}...")
        
        # Create multi-segment video
        size = random.choice(self.resolutions)
        segments = []
        
        for i in range(3):
            duration = random.randint(3, 8)
            color = random.choice(self.colors)
            clip = self.generate_color_clip(duration, color, size)
            segments.append(clip)
        
        full_video = concatenate_videoclips(segments)
        
        # Save video
        output_path = self.output_dir / f"cut_{video_id}.mp4"
        full_video.write_videofile(str(output_path), fps=24, verbose=False, logger=None)
        
        # Generate cutting label
        cut_start = segments[0].duration
        cut_end = segments[0].duration + segments[1].duration
        
        label = {
            "video_id": f"cut_{video_id}",
            "prompt": f"Cut video from {cut_start}s to {cut_end}s",
            "operations": [
                {
                    "type": "cut",
                    "parameters": {
                        "start_time": cut_start,
                        "end_time": cut_end
                    }
                }
            ],
            "metadata": {
                "total_duration": full_video.duration,
                "num_segments": 3,
                "synthetic": True
            }
        }
        
        return label
    
    def generate_effect_example(self, video_id: int) -> Dict:
        """Generate video with effects example"""
        print(f"Generating effect example {video_id}...")
        
        # Base video
        duration = random.choice(self.durations)
        size = random.choice(self.resolutions)
        
        base_clip = self.generate_gradient_clip(duration, size)
        
        # Apply random effect
        effect_type = random.choice(self.effects)
        
        if effect_type == 'fadein':
            final_clip = base_clip.fx(vfx.fadein, 1.0)
            effect_params = {"duration": 1.0}
        elif effect_type == 'fadeout':
            final_clip = base_clip.fx(vfx.fadeout, 1.0)
            effect_params = {"duration": 1.0}
        elif effect_type == 'speedx':
            speed = random.choice([0.5, 2.0])
            final_clip = base_clip.fx(vfx.speedx, speed)
            effect_params = {"speed": speed}
        else:
            final_clip = base_clip
            effect_params = {}
        
        # Save video
        output_path = self.output_dir / f"effect_{video_id}.mp4"
        final_clip.write_videofile(str(output_path), fps=24, verbose=False, logger=None)
        
        label = {
            "video_id": f"effect_{video_id}",
            "prompt": f"Apply {effect_type} effect to video",
            "operations": [
                {
                    "type": "apply_effect",
                    "parameters": {
                        "effect": effect_type,
                        **effect_params
                    }
                }
            ],
            "metadata": {
                "duration": duration,
                "synthetic": True
            }
        }
        
        return label
    
    def generate_merge_example(self, video_id: int) -> Dict:
        """Generate video merging example"""
        print(f"Generating merge example {video_id}...")
        
        # Create two clips
        size = random.choice(self.resolutions)
        duration1 = random.randint(3, 7)
        duration2 = random.randint(3, 7)
        
        clip1 = self.generate_color_clip(duration1, random.choice(self.colors), size)
        clip2 = self.generate_color_clip(duration2, random.choice(self.colors), size)
        
        # Save individual clips
        clip1_path = self.output_dir / f"merge_{video_id}_clip1.mp4"
        clip2_path = self.output_dir / f"merge_{video_id}_clip2.mp4"
        
        clip1.write_videofile(str(clip1_path), fps=24, verbose=False, logger=None)
        clip2.write_videofile(str(clip2_path), fps=24, verbose=False, logger=None)
        
        # Merge clips
        merged = concatenate_videoclips([clip1, clip2])
        output_path = self.output_dir / f"merge_{video_id}_result.mp4"
        merged.write_videofile(str(output_path), fps=24, verbose=False, logger=None)
        
        label = {
            "video_id": f"merge_{video_id}",
            "prompt": "Merge two video clips",
            "operations": [
                {
                    "type": "merge",
                    "parameters": {
                        "clips": [str(clip1_path), str(clip2_path)],
                        "transition": "none"
                    }
                }
            ],
            "metadata": {
                "total_duration": merged.duration,
                "num_clips": 2,
                "synthetic": True
            }
        }
        
        return label
    
    def generate_complex_example(self, video_id: int) -> Dict:
        """Generate complex multi-operation example"""
        print(f"Generating complex example {video_id}...")
        
        # Create base video
        size = random.choice(self.resolutions)
        duration = random.choice([15, 20, 25])
        
        base_clip = self.generate_gradient_clip(duration, size)
        
        # Apply multiple operations
        operations = []
        
        # 1. Fade in
        final_clip = base_clip.fx(vfx.fadein, 1.0)
        operations.append({
            "type": "apply_effect",
            "parameters": {"effect": "fadein", "duration": 1.0}
        })
        
        # 2. Add text
        try:
            text = f"Complex Edit {video_id}"
            txt_clip = TextClip(
                text,
                fontsize=60,
                color='white',
                font='Arial'
            ).set_duration(duration).set_position('center')
            
            final_clip = CompositeVideoClip([final_clip, txt_clip])
            operations.append({
                "type": "add_text",
                "parameters": {
                    "text": text,
                    "position": "center",
                    "start_time": 0,
                    "end_time": duration
                }
            })
        except:
            pass
        
        # 3. Fade out
        final_clip = final_clip.fx(vfx.fadeout, 1.0)
        operations.append({
            "type": "apply_effect",
            "parameters": {"effect": "fadeout", "duration": 1.0}
        })
        
        # Save video
        output_path = self.output_dir / f"complex_{video_id}.mp4"
        final_clip.write_videofile(str(output_path), fps=24, verbose=False, logger=None)
        
        label = {
            "video_id": f"complex_{video_id}",
            "prompt": f"Apply fade in, add text, and fade out to video",
            "operations": operations,
            "metadata": {
                "duration": duration,
                "num_operations": len(operations),
                "synthetic": True
            }
        }
        
        return label
    
    def generate_dataset(self, num_samples: int = 100):
        """Generate complete synthetic dataset"""
        print(f"\n🎬 Generating {num_samples} synthetic training samples...")
        print(f"Output directory: {self.output_dir}\n")
        
        labels = []
        
        # Generate different types of examples
        examples_per_type = num_samples // 5
        
        # Text overlay examples
        for i in range(examples_per_type):
            try:
                label = self.generate_text_overlay_example(i)
                labels.append(label)
            except Exception as e:
                print(f"Error generating text example {i}: {e}")
        
        # Cut examples
        for i in range(examples_per_type):
            try:
                label = self.generate_cut_example(i)
                labels.append(label)
            except Exception as e:
                print(f"Error generating cut example {i}: {e}")
        
        # Effect examples
        for i in range(examples_per_type):
            try:
                label = self.generate_effect_example(i)
                labels.append(label)
            except Exception as e:
                print(f"Error generating effect example {i}: {e}")
        
        # Merge examples
        for i in range(examples_per_type):
            try:
                label = self.generate_merge_example(i)
                labels.append(label)
            except Exception as e:
                print(f"Error generating merge example {i}: {e}")
        
        # Complex examples
        for i in range(examples_per_type):
            try:
                label = self.generate_complex_example(i)
                labels.append(label)
            except Exception as e:
                print(f"Error generating complex example {i}: {e}")
        
        # Save labels
        labels_path = self.output_dir / "labels.json"
        with open(labels_path, 'w') as f:
            json.dump(labels, f, indent=2)
        
        print(f"\n✅ Generated {len(labels)} synthetic training samples!")
        print(f"📁 Videos: {self.output_dir}")
        print(f"📋 Labels: {labels_path}")
        
        return labels


if __name__ == "__main__":
    generator = SyntheticDataGenerator()
    generator.generate_dataset(num_samples=100)
