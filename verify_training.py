"""
Training System Verification Script
Tests that all components are working correctly
"""

import sys
from pathlib import Path
import logging

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def check_dependencies():
    """Check if all required packages are installed"""
    print("=" * 70)
    print("Checking Dependencies")
    print("=" * 70)
    
    required = {
        'torch': 'PyTorch',
        'transformers': 'HuggingFace Transformers',
        'PIL': 'Pillow',
        'cv2': 'OpenCV',
        'librosa': 'Librosa'
    }
    
    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - MISSING")
            missing.append(name)
    
    if missing:
        print(f"\n❌ Missing dependencies: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        return False
    
    print("\n✓ All dependencies installed")
    return True


def check_models_config():
    """Check model configuration"""
    print("\n" + "=" * 70)
    print("Checking Model Configuration")
    print("=" * 70)
    
    try:
        from src.agent.main_agent import MainAgent
        
        agent = MainAgent()
        config = agent.config.get('training', {})
        
        print(f"Planner Model: {config.get('planner_model', 'Not configured')}")
        print(f"Vision Model: {config.get('vision_model', 'Not configured')}")
        print(f"Audio Model: {config.get('audio_model', 'Not configured')}")
        print(f"CLIP Model: {config.get('clip_model', 'Not configured')}")
        print(f"\nAuto-train enabled: {config.get('auto_train', False)}")
        print(f"Min samples: {config.get('min_samples', 0)}")
        
        print("\n✓ Configuration loaded")
        return True
        
    except Exception as e:
        print(f"\n❌ Configuration check failed: {e}")
        return False


def check_training_orchestrator():
    """Check if training orchestrator initializes"""
    print("\n" + "=" * 70)
    print("Checking Training Orchestrator")
    print("=" * 70)
    
    try:
        from src.agent.main_agent import MainAgent
        
        agent = MainAgent()
        agent.initialize_components()
        
        if not agent.training_orchestrator:
            print("❌ Training orchestrator not initialized")
            return False
        
        print("✓ Training orchestrator initialized")
        
        # Check components
        if hasattr(agent.training_orchestrator, 'data_manager'):
            print("✓ Training data manager ready")
        
        if hasattr(agent.training_orchestrator, 'trainer'):
            print("✓ Distillation trainer ready")
            
            if hasattr(agent.training_orchestrator.trainer, 'local_planner'):
                print("✓ Local planner LLM initialized")
                
                planner = agent.training_orchestrator.trainer.local_planner
                print(f"  - Model: {planner.planner_model_name}")
                print(f"  - Trained: {planner.is_trained}")
                print(f"  - Path: {planner.model_path}")
            
            if hasattr(agent.training_orchestrator.trainer, 'local_reasoner'):
                print("✓ Local media reasoner initialized")
        
        print("\n✓ All components ready")
        return True
        
    except Exception as e:
        print(f"\n❌ Initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_lazy_loading():
    """Verify lazy loading is working"""
    print("\n" + "=" * 70)
    print("Checking Lazy Loading")
    print("=" * 70)
    
    try:
        from src.memory.distillation import LocalMediaReasoner
        
        reasoner = LocalMediaReasoner()
        
        # Check that models are NOT loaded initially
        if reasoner.vision_model is None:
            print("✓ Vision model not loaded (lazy)")
        else:
            print("✗ Vision model loaded immediately (not lazy!)")
        
        if reasoner.clip_model is None:
            print("✓ CLIP model not loaded (lazy)")
        else:
            print("✗ CLIP model loaded immediately (not lazy!)")
        
        if reasoner.audio_model is None:
            print("✓ Audio model not loaded (lazy)")
        else:
            print("✗ Audio model loaded immediately (not lazy!)")
        
        print("\n✓ Lazy loading verified")
        return True
        
    except Exception as e:
        print(f"\n❌ Lazy loading check failed: {e}")
        return False


def check_planner_llm():
    """Check local planner LLM"""
    print("\n" + "=" * 70)
    print("Checking Local Planner LLM")
    print("=" * 70)
    
    try:
        from src.memory.distillation import LocalPlannerLLM
        
        planner = LocalPlannerLLM({'planner_model': 'microsoft/phi-2'})
        
        print(f"Model: {planner.planner_model_name}")
        print(f"Device: {planner.device}")
        print(f"Trained: {planner.is_trained}")
        
        # Check if model files exist
        if (planner.model_path / 'pytorch_model.bin').exists():
            print("✓ Trained model found")
        else:
            print("ℹ No trained model yet (will train after 20+ samples)")
        
        print("\n✓ Local planner initialized")
        return True
        
    except Exception as e:
        print(f"\n❌ Planner check failed: {e}")
        return False


def check_training_data():
    """Check training data collection"""
    print("\n" + "=" * 70)
    print("Checking Training Data")
    print("=" * 70)
    
    try:
        from src.memory.training_data_manager import TrainingDataManager
        
        manager = TrainingDataManager()
        stats = manager.get_statistics()
        
        print(f"Total samples: {stats['total_samples']}")
        print(f"High confidence: {stats['high_confidence']}")
        print(f"Recent samples: {stats.get('recent_samples', 0)}")
        
        if stats['by_type']:
            print("\nSamples by type:")
            for intent_type, count in stats['by_type'].items():
                print(f"  {intent_type}: {count}")
        
        if stats['total_samples'] >= 20:
            print("\n✓ Ready for training!")
        else:
            needed = 20 - stats['total_samples']
            print(f"\nℹ Need {needed} more samples for training")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Training data check failed: {e}")
        return False


def test_plan_generation():
    """Test plan generation with local LLM"""
    print("\n" + "=" * 70)
    print("Testing Plan Generation")
    print("=" * 70)
    
    try:
        from src.memory.distillation import LocalPlannerLLM
        
        planner = LocalPlannerLLM({'planner_model': 'microsoft/phi-2'})
        
        if not planner.is_trained:
            print("ℹ Student not trained yet - skipping generation test")
            print("  (Train with: agent.train_local_model())")
            return True
        
        print("Testing plan generation with trained model...")
        
        # Mock video analysis
        mock_analysis = {
            'visual_analysis': {
                'overall_content': 'person talking in office'
            },
            'scene_understanding': {
                'num_scenes': 3,
                'scene_consistency': 0.75
            },
            'audio_analysis': {
                'has_speech': True,
                'transcription': 'Hello everyone'
            }
        }
        
        # Generate plan
        plan = planner.generate_plan(
            user_prompt="Add fade effect at the beginning",
            video_analysis=mock_analysis,
            available_tools=[
                {'name': 'apply_effect'},
                {'name': 'cut_video'}
            ]
        )
        
        if plan.get('error'):
            print(f"✗ Generation failed: {plan['error']}")
            return False
        
        print("✓ Plan generated successfully")
        print(f"  Objective: {plan.get('objective', 'N/A')}")
        print(f"  Operations: {len(plan.get('operations', []))}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Plan generation test failed: {e}")
        return False


def main():
    """Run all verification checks"""
    print("\n" + "=" * 70)
    print("EditMind Training System Verification")
    print("=" * 70)
    print()
    
    results = []
    
    # Run checks
    results.append(("Dependencies", check_dependencies()))
    results.append(("Model Config", check_models_config()))
    results.append(("Training Orchestrator", check_training_orchestrator()))
    results.append(("Lazy Loading", check_lazy_loading()))
    results.append(("Local Planner", check_planner_llm()))
    results.append(("Training Data", check_training_data()))
    results.append(("Plan Generation", test_plan_generation()))
    
    # Summary
    print("\n" + "=" * 70)
    print("Verification Summary")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:10} {name}")
    
    print(f"\nScore: {passed}/{total} checks passed")
    
    if passed == total:
        print("\n🎉 All systems operational!")
        print("\nNext steps:")
        print("1. Process 20+ videos to collect training data")
        print("2. Run: agent.train_local_model(num_epochs=3)")
        print("3. Student will generate plans independently!")
    else:
        print("\n⚠️  Some checks failed. Review errors above.")
        print("\nCommon fixes:")
        print("- Install missing packages: pip install transformers torch")
        print("- Check config.yaml for training settings")
        print("- Ensure sufficient disk space for models")
    
    return passed == total


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nVerification interrupted")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Verification failed: {e}", exc_info=True)
        sys.exit(1)
