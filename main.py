"""
EditMind MVP - Main Entry Point
AI-Powered Video Editing with Agent-Based Learning
"""

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.agent import MainAgent


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('editmind.log')
        ]
    )


def main():
    """Main application entry point"""
    # Load environment variables
    load_dotenv()
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("EditMind MVP - Starting")
    logger.info("=" * 60)
    
    try:
        # Initialize the main agent
        agent = MainAgent(config_path="./config/config.yaml")
        
        # For MVP, we'll test with a simple interaction
        logger.info("\nAgent initialized successfully!")
        logger.info(f"Agent stats: {agent.get_stats()}")
        
        # Example usage (will be replaced with CLI/API later)
        print("\n" + "=" * 60)
        print("EditMind MVP - AI Video Editor")
        print("=" * 60)
        print("\nAgent initialized and ready!")
        print("\nAvailable commands:")
        print("  - process: Process a video editing request")
        print("  - stats: Show agent statistics")
        print("  - quit: Exit the application")
        print("\n" + "=" * 60)
        
        # Simple REPL for testing
        while True:
            try:
                command = input("\nCommand: ").strip().lower()
                
                if command == "quit":
                    print("Goodbye!")
                    break
                
                elif command == "stats":
                    stats = agent.get_stats()
                    print("\nAgent Statistics:")
                    for key, value in stats.items():
                        print(f"  {key}: {value}")
                
                elif command == "process":
                    # Get media files (can be multiple)
                    print("\nEnter media files (one per line, empty line to finish):")
                    media_paths = []
                    while True:
                        path = input(f"  File {len(media_paths) + 1} (or press Enter to finish): ").strip()
                        if not path:
                            break
                        media_paths.append(path)
                    
                    if not media_paths:
                        print("No media files provided, skipping...")
                        continue
                    
                    prompt = input("\nEditing request: ").strip()
                    
                    if prompt:
                        print("\n" + "="*60)
                        print(f"Processing {len(media_paths)} media file(s)...")
                        print("="*60)
                        
                        result = agent.process_request(
                            user_prompt=prompt,
                            media_paths=media_paths if len(media_paths) > 1 else media_paths[0]
                        )
                        
                        print("\n📊 Result:")
                        print(f"  Success: {'✓' if result['success'] else '✗'} {result['success']}")
                        print(f"  Message: {result['message']}")
                        
                        if result.get('plan'):
                            plan = result['plan']
                            print(f"\n📋 Plan Details:")
                            print(f"  Source: {plan.get('source', 'unknown')}")
                            print(f"  Operations: {len(plan.get('operations', []))}")
                            if plan.get('complexity'):
                                print(f"  Complexity: {plan['complexity']}")
                            if plan.get('estimated_duration'):
                                print(f"  Estimated time: {plan['estimated_duration']}s")
                            
                            # Show analysis if available
                            if plan.get('analysis'):
                                analysis = plan['analysis']
                                media_count = len(analysis.get('media_files', []))
                                if media_count:
                                    print(f"  Media analyzed: {media_count} file(s)")
                            
                            # Show custom code info
                            if plan.get('custom_code', {}).get('needed'):
                                functions = plan['custom_code'].get('functions', [])
                                print(f"  Custom VFX code: {len(functions)} function(s) generated")
                        
                        if result.get('operations_completed'):
                            print(f"  Operations completed: {', '.join(result['operations_completed'])}")
                        
                        if result.get('error'):
                            print(f"  Error: {result['error']}")
                        
                        print("="*60)
                
                else:
                    print(f"Unknown command: {command}")
            
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error: {e}", exc_info=True)
                print(f"\nError: {e}")
    
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        print(f"\nFatal error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
