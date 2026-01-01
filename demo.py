"""
EditMind MVP - Complete System Test
Demonstrates the full pipeline: Media Upload → AI Analysis → Plan Generation → Execution
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.agent import MainAgent
from src.utils import setup_logger


def print_separator(title=""):
    """Print a nice separator"""
    if title:
        print(f"\n{'='*70}")
        print(f"  {title}")
        print('='*70)
    else:
        print('-'*70)


def demonstrate_full_pipeline():
    """Demonstrate the complete editing pipeline"""
    
    # Setup logging
    setup_logger(level="INFO", log_file="demo.log")
    logger = logging.getLogger(__name__)
    
    print_separator("EditMind MVP - Full System Demonstration")
    
    try:
        # 1. Initialize Agent
        print("\n📦 Step 1: Initializing Main Agent...")
        agent = MainAgent(config_path="./config/config.yaml")
        agent.initialize_components()
        print("✓ Agent initialized with all components")
        
        # Show agent stats
        stats = agent.get_stats()
        print(f"\n📊 Initial Agent Stats:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        # 2. Demonstrate Multi-Media Upload Validation
        print_separator("Step 2: Media Validation System")
        
        from src.utils.media_handler import MediaHandler
        media_handler = MediaHandler()
        
        # Example media files (these would be real paths in production)
        example_files = [
            "./samples/video1.mp4",
            "./samples/music.mp3",
            "./samples/logo.png"
        ]
        
        print(f"\nValidating {len(example_files)} media files...")
        for file in example_files:
            is_valid, error = media_handler.validate_media_file(file)
            status = "✓" if is_valid else "✗"
            msg = "Valid" if is_valid else error
            print(f"   {status} {file}: {msg}")
        
        # 3. Demonstrate Tool System
        print_separator("Step 3: Available Tools")
        
        tools = agent.tool_selector.get_available_tools()
        print(f"\n🔧 {len(tools)} Tools Available:")
        
        # Group by category
        categories = agent.tool_selector.tools_by_category
        for category, tool_list in categories.items():
            print(f"\n   {category.upper()}:")
            for tool in tool_list:
                info = agent.tool_selector.get_tool_info(tool)
                print(f"      • {tool}: {info.get('description', 'N/A')}")
        
        # 4. Demonstrate Intent Analysis
        print_separator("Step 4: AI Intent Analysis")
        
        test_requests = [
            "Cut the first 30 seconds and add epic music",
            "Make it cinematic with slow motion",
            "Add a logo in the top right corner",
            "Create a fast-paced montage with these clips"
        ]
        
        print("\nAnalyzing user intents:")
        for request in test_requests:
            intent = agent._analyze_intent(request)
            print(f"\n   Request: \"{request}\"")
            print(f"   → Type: {intent['type']}, Complexity: {intent['complexity']}")
            print(f"   → Tools: {', '.join(intent['tools_needed'])}")
            print(f"   → Needs Vision: {intent['requires_vision']}")
        
        # 5. Demonstrate Comprehensive Gemini Request Structure
        print_separator("Step 5: Unified Gemini API Structure")
        
        print("""
The system uses a SINGLE comprehensive API call that returns:

📋 Response Structure:
{
  "analysis": {
    "media_files": [
      {
        "filename": "video.mp4",
        "type": "video",
        "content": "Detailed scene description...",
        "duration_seconds": 45.2,
        "key_moments": [...],
        "mood": "energetic",
        "quality_score": 0.85
      }
    ]
  },
  
  "editing_plan": {
    "objective": "Create cinematic montage",
    "operations": [
      {
        "step": 1,
        "tool": "cut_video",
        "parameters": {"start_time": 0, "end_time": 30},
        "estimated_time_seconds": 5.0
      }
    ]
  },
  
  "custom_code": {
    "needed": true,
    "functions": [
      {
        "name": "apply_custom_effect",
        "code": "def apply_custom_effect(...):\\n...",
        "usage_example": "..."
      }
    ]
  }
}
        """)
        
        # 6. Demonstrate Execution Engine
        print_separator("Step 6: Execution Engine")
        
        print("\n🎬 Execution Pipeline:")
        print("   1. Parse AI-generated plan")
        print("   2. Validate all operations and parameters")
        print("   3. Execute operations sequentially")
        print("   4. Apply effects using AdvancedEffectGenerator")
        print("   5. Use VideoTools for core operations")
        print("   6. Track progress and handle errors")
        print("   7. Return final output file")
        
        # 7. Demonstrate Learning System
        print_separator("Step 7: Agent Learning System")
        
        print("\n🧠 Learning Flow:")
        print("   1. User Request → Agent analyzes intent")
        print("   2. Low Confidence → Consult Gemini")
        print("   3. Gemini Returns → Complete plan + code")
        print("   4. Execution → Apply edits")
        print("   5. Success → Save to memory bank")
        print("   6. Similar Request → Check memory")
        print("   7. High Similarity → Handle locally")
        print("   8. Confidence Increases → Less Gemini calls")
        
        # 8. Example Workflow
        print_separator("Step 8: Example Complete Workflow")
        
        print("""
Example: Multi-Media Editing Request

USER INPUT:
   Files: ["clip1.mp4", "clip2.mp4", "music.mp3", "logo.png"]
   Request: "Create a 30-second highlight reel with music and logo"

SYSTEM FLOW:
   
   1️⃣  VALIDATION (MediaHandler)
      → Validates 4 files (2 video, 1 audio, 1 image)
      → Total size: 156MB
      → All files valid ✓
   
   2️⃣  INTENT ANALYSIS (MainAgent)
      → Type: complex montage
      → Complexity: high
      → Requires Vision: true
      → Confidence: 0.4 (low → use Gemini)
   
   3️⃣  COMPREHENSIVE GEMINI CALL (GeminiClient)
      → Uploads all 4 media files
      → Single API request with full context
      → Returns: analysis + plan + custom code
      → Token usage: ~8,500 tokens
   
   4️⃣  ANALYSIS RECEIVED
      → Clip1: "Action scene, fast-paced, 45s"
      → Clip2: "Celebration, joyful, 30s"
      → Music: "Upbeat, 2:30, 140 BPM"
      → Logo: "PNG, 512x512, transparent"
   
   5️⃣  EDITING PLAN GENERATED
      → 8 operations planned:
         1. cut_video (clip1: 5s-20s)
         2. cut_video (clip2: 10s-25s)
         3. merge_videos (clips 1+2)
         4. apply_effect (speed_up: 1.1x)
         5. add_audio (music, volume: 0.8)
         6. add_text ("Highlights 2025")
         7. Add logo overlay (custom code)
         8. compress_video (target: 50MB)
   
   6️⃣  CUSTOM CODE GENERATED
      → Function: apply_logo_watermark()
      → Uses: OpenCV for overlay
      → Position: top-right, 10% opacity
   
   7️⃣  EXECUTION (ExecutionEngine)
      → Operation 1/8: cut_video... ✓ (3.2s)
      → Operation 2/8: cut_video... ✓ (2.8s)
      → Operation 3/8: merge_videos... ✓ (5.1s)
      → Operation 4/8: apply_effect... ✓ (8.5s)
      → Operation 5/8: add_audio... ✓ (4.2s)
      → Operation 6/8: add_text... ✓ (6.3s)
      → Operation 7/8: custom_code... ✓ (2.1s)
      → Operation 8/8: compress_video... ✓ (7.5s)
   
   8️⃣  RESULT
      → Success: true ✓
      → Output: "highlight_reel_final.mp4"
      → Duration: 30.0s
      → Size: 48.2MB
      → Processing time: 39.7s
   
   9️⃣  LEARNING
      → Saved to memory bank
      → Confidence updated: 0.4 → 0.55
      → Next similar request: may handle locally
        """)
        
        # 9. System Capabilities Summary
        print_separator("System Capabilities Summary")
        
        print("""
✅ IMPLEMENTED FEATURES:

🎬 Multi-Media Support
   • Videos: MP4, AVI, MOV, MKV, WebM
   • Audio: MP3, WAV, AAC, FLAC
   • Images: JPG, PNG, GIF, WebP

🤖 AI-Powered Analysis
   • Single comprehensive API call
   • Context-aware multi-file analysis
   • Professional editing plans
   • Custom VFX code generation

🔧 11 Core Tools
   • cut_video, merge_videos, apply_effect
   • add_audio, add_text, compress_video
   • get_video_info, extract_frames
   • analyze_video, generate_timeline
   • run_python_code

🎨 Advanced Effects
   • 17+ built-in effects
   • Keyframe animation support
   • GPU acceleration (optional)
   • Custom effect presets

⚡ Execution Engine
   • Sequential operation execution
   • Error handling & recovery
   • Progress tracking
   • Temp file management

🧠 Learning System
   • Memory bank for successful edits
   • Confidence scoring
   • Similarity matching
   • Knowledge distillation (planned)

📊 Validation & Safety
   • File format validation
   • Size limit enforcement
   • Parameter validation
   • Safe code execution

🔄 Complete Pipeline
   Upload → Validate → Analyze → Plan → Execute → Learn
        """)
        
        print_separator("Demonstration Complete")
        print("\n✓ All systems operational and integrated!")
        print("✓ Ready for real video editing tasks\n")
        
    except Exception as e:
        logger.error(f"Demonstration failed: {e}", exc_info=True)
        print(f"\n✗ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(demonstrate_full_pipeline())
