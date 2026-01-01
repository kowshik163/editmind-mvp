"""
Training System Demo
Demonstrates knowledge distillation and local model reasoning
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.agent.main_agent import MainAgent
from src.memory.training_orchestrator import TrainingOrchestrator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_training_system():
    """Demonstrate the complete training and distillation system"""
    
    print("=" * 70)
    print("EditMind MVP - Training & Distillation Demo")
    print("=" * 70)
    print()
    
    # Initialize agent
    print("1. Initializing Main Agent with Training System...")
    agent = MainAgent()
    agent.initialize_components()
    
    if not agent.training_orchestrator:
        print("❌ Training orchestrator not initialized")
        print("   Make sure all dependencies are installed:")
        print("   pip install transformers torch pillow librosa")
        return
    
    print("✓ Training orchestrator ready")
    print()
    
    # Check training progress
    print("2. Checking Training Progress...")
    stats = agent.get_training_stats()
    print(f"   Total samples: {stats['total_samples']}")
    print(f"   Ready for training: {stats['ready_for_training']}")
    print(f"   Student enabled: {stats['student_enabled']}")
    print(f"   Samples needed: {stats['min_samples_needed']}")
    print()
    
    # Demo 1: Process with student pre-analysis
    print("3. Demo: Request Processing with Student Analysis")
    print("-" * 70)
    
    test_video = "./test_assets/sample_video.mp4"
    
    if not os.path.exists(test_video):
        print(f"⚠️  Test video not found: {test_video}")
        print("   Creating placeholder for demonstration...")
        os.makedirs("./test_assets", exist_ok=True)
        
        # Show what would happen
        print()
        print("   If video existed, the flow would be:")
        print("   1. Student analyzes video (BLIP-2 + CLIP + Whisper)")
        print("   2. Student provides: scenes, audio, suggestions")
        print("   3. Gemini receives student analysis as context")
        print("   4. Student reasons about each operation")
        print("   5. Operations execute with student guidance")
        print("   6. Student validates final output")
        print("   7. Successful edit saved as training sample")
        print()
        
    else:
        # Process with full student reasoning
        print(f"   Processing: {test_video}")
        print(f"   Request: 'Add a fade effect at the beginning'")
        print()
        
        result = agent.process_request(
            user_prompt="Add a fade effect at the beginning",
            media_paths=test_video
        )
        
        if result['success']:
            print(f"   ✓ Edit completed: {result.get('final_output')}")
            
            # Show student contributions
            if result.get('post_edit_analysis'):
                confidence = result['post_edit_analysis'].get('confidence', 0)
                print(f"   Student validation confidence: {confidence:.2f}")
            
        else:
            print(f"   ❌ Edit failed: {result.get('error')}")
    
    print()
    
    # Demo 2: Manual training
    print("4. Demo: Training Student Model")
    print("-" * 70)
    
    if stats['total_samples'] >= 10:
        print(f"   Training on {stats['total_samples']} samples...")
        print("   Note: This may take several minutes with real data")
        print()
        
        # Trigger training (would actually train in production)
        agent.train_local_model(num_epochs=1)
        
        print("   ✓ Training configuration saved")
        print("   In production, this would fine-tune BLIP-2, CLIP, and Whisper")
        
    else:
        print(f"   ⚠️  Need more samples for training ({stats['total_samples']}/10)")
        print("   Process more videos to collect training data")
    
    print()
    
    # Demo 3: Local model capabilities
    print("5. Demo: Student Model Capabilities")
    print("-" * 70)
    
    if os.path.exists(test_video):
        print("   Analyzing video with student model...")
        
        student_result = agent.training_orchestrator.analyze_with_student(
            video_path=test_video,
            user_prompt="Analyze this video"
        )
        
        analysis = student_result.get('analysis', {})
        
        print()
        print("   Visual Analysis:")
        visual = analysis.get('visual_analysis', {})
        print(f"   - Content: {visual.get('overall_content', 'N/A')[:100]}...")
        
        print()
        print("   Scene Understanding:")
        scenes = analysis.get('scene_understanding', {})
        print(f"   - Number of scenes: {scenes.get('num_scenes', 0)}")
        print(f"   - Consistency: {scenes.get('scene_consistency', 0):.2f}")
        
        print()
        print("   Audio Analysis:")
        audio = analysis.get('audio_analysis', {})
        print(f"   - Has speech: {audio.get('has_speech', False)}")
        print(f"   - Transcription: {audio.get('transcription', 'N/A')[:100]}...")
        
        print()
        print("   Editing Suggestions:")
        for i, suggestion in enumerate(analysis.get('editing_suggestions', [])[:3], 1):
            print(f"   {i}. {suggestion}")
        
    else:
        print("   Skipped (no test video)")
    
    print()
    
    # Demo 4: Operation reasoning
    print("6. Demo: Student Reasoning About Operations")
    print("-" * 70)
    
    if agent.training_orchestrator and os.path.exists(test_video):
        # Get video analysis first
        student_result = agent.training_orchestrator.analyze_with_student(
            video_path=test_video,
            user_prompt="Analyze"
        )
        
        # Reason about a cut operation
        reasoning = agent.training_orchestrator.local_reasoner.reason_about_edit(
            operation='cut_video',
            parameters={'start_time': 5, 'end_time': 15},
            video_analysis=student_result['analysis']
        )
        
        print("   Operation: cut_video")
        print("   Parameters: start=5s, end=15s")
        print()
        print(f"   Student Confidence: {reasoning.get('confidence', 0):.2f}")
        print()
        print("   Recommendations:")
        for rec in reasoning.get('recommendations', []):
            print(f"   - {rec}")
        
        if reasoning.get('warnings'):
            print()
            print("   Warnings:")
            for warn in reasoning['warnings']:
                print(f"   ⚠️  {warn}")
    
    else:
        print("   Skipped (training orchestrator not ready)")
    
    print()
    
    # Demo 5: Export training data
    print("7. Demo: Export Training Data")
    print("-" * 70)
    
    if agent.training_orchestrator and stats['total_samples'] > 0:
        output_file = "./data/training_export.jsonl"
        
        print(f"   Exporting to: {output_file}")
        agent.training_orchestrator.data_manager.export_for_fine_tuning(
            output_file=output_file,
            format='jsonl'
        )
        
        if os.path.exists(output_file):
            size = os.path.getsize(output_file)
            print(f"   ✓ Exported {stats['total_samples']} samples ({size} bytes)")
        else:
            print("   ⚠️  Export file not created")
    
    else:
        print("   Skipped (no training data yet)")
    
    print()
    
    # Summary
    print("=" * 70)
    print("Training System Summary")
    print("=" * 70)
    print()
    print("Components Demonstrated:")
    print("  ✓ Training Data Manager - Collects successful edits")
    print("  ✓ Local Media Reasoner - Analyzes with BLIP-2/CLIP/Whisper")
    print("  ✓ Distillation Trainer - Fine-tunes student from teacher")
    print("  ✓ Training Orchestrator - Manages training lifecycle")
    print()
    print("Three-Phase Reasoning:")
    print("  ✓ Pre-Edit: Student analyzes media before Gemini")
    print("  ✓ During-Edit: Student reasons about operations")
    print("  ✓ Post-Edit: Student validates output quality")
    print()
    print("Open-Source Models:")
    print("  • BLIP-2 (2.7B) - Vision-language understanding")
    print("  • CLIP (151M) - Visual embeddings and scene detection")
    print("  • Whisper (74M) - Audio transcription and analysis")
    print()
    
    # Next steps
    print("Next Steps:")
    print("  1. Add test videos to ./test_assets/")
    print("  2. Process 20+ videos to collect training data")
    print("  3. Run training: agent.train_local_model()")
    print("  4. Student will gradually reduce Gemini usage")
    print()
    print("Configuration: config/config.yaml (training section)")
    print("Documentation: docs/TRAINING_SYSTEM.md")
    print()


def demo_training_data_collection():
    """Demo training data collection from multiple edits"""
    
    print("=" * 70)
    print("Training Data Collection Demo")
    print("=" * 70)
    print()
    
    from src.memory.training_data_manager import TrainingDataManager
    
    manager = TrainingDataManager()
    
    print("Simulating successful edits...")
    print()
    
    # Simulate some training samples
    sample_requests = [
        ("Cut first 10 seconds", "cutting"),
        ("Add fade effect", "effects"),
        ("Merge two clips", "merging"),
        ("Add background music", "audio"),
        ("Add title text", "text")
    ]
    
    for i, (prompt, intent) in enumerate(sample_requests, 1):
        print(f"{i}. Request: '{prompt}' ({intent})")
        
        # Would normally come from actual execution
        sample_result = {
            'success': True,
            'operations_completed': ['some_tool'],
            'final_output': f'output_{i}.mp4'
        }
        
        # Add to training data
        saved = manager.add_training_sample(
            user_prompt=prompt,
            media_info=[{'path': 'video.mp4', 'type': 'video'}],
            gemini_analysis={'content': 'sample analysis'},
            gemini_plan={'operations': []},
            execution_result=sample_result,
            confidence=0.9
        )
        
        if saved:
            print(f"   ✓ Saved as training sample")
        print()
    
    # Show statistics
    stats = manager.get_statistics()
    print("=" * 70)
    print("Training Data Statistics")
    print("=" * 70)
    print(f"Total samples: {stats['total_samples']}")
    print(f"High confidence: {stats['high_confidence']}")
    print()
    print("By type:")
    for intent_type, count in stats['by_type'].items():
        print(f"  {intent_type}: {count}")
    print()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Training System Demo")
    parser.add_argument(
        '--mode',
        choices=['full', 'collection'],
        default='full',
        help='Demo mode: full or collection'
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode == 'full':
            demo_training_system()
        else:
            demo_training_data_collection()
            
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"\n❌ Error: {e}")
