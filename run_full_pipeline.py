"""
Complete end-to-end pipeline for threat detection
Runs all models and generates comprehensive reports
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from advanced_main import main as run_advanced
from train_supervised import main as run_supervised
from utils import ProgressTracker, print_summary

def main():
    print("""
    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║                                                                           ║
    ║     CYBERSECURITY WEB THREAT DETECTION - FULL PIPELINE                   ║
    ║                                                                           ║
    ║     Deep Learning & Machine Learning System                              ║
    ║                                                                           ║
    ╚═══════════════════════════════════════════════════════════════════════════╝
    """)
    
    tracker = ProgressTracker(2)
    
    try:
        # Run unsupervised detection
        tracker.update("Running Advanced Unsupervised Detection")
        print("\n" + "▶" * 40)
        print("PHASE 1: UNSUPERVISED ANOMALY DETECTION")
        print("▶" * 40 + "\n")
        run_advanced()
        
        # Run supervised learning
        tracker.update("Running Supervised Learning")
        print("\n" + "▶" * 40)
        print("PHASE 2: SUPERVISED LEARNING")
        print("▶" * 40 + "\n")
        run_supervised()
        
        tracker.complete()
        
        print("""
        ╔═══════════════════════════════════════════════════════════════════════════╗
        ║                                                                           ║
        ║     ✓ PIPELINE COMPLETE!                                                 ║
        ║                                                                           ║
        ║     Check the following directories for results:                         ║
        ║     • results/ - CSV files with predictions                              ║
        ║     • plots/ - Visualizations and charts                                 ║
        ║     • models/ - Saved trained models                                     ║
        ║                                                                           ║
        ╚═══════════════════════════════════════════════════════════════════════════╝
        """)
        
    except Exception as e:
        print(f"\n❌ Error in pipeline: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
