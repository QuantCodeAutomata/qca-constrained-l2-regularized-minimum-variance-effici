#!/usr/bin/env python
"""
Main script to run all portfolio optimization experiments.
"""

import sys
import traceback
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import initialize_results_md, get_library_versions, append_to_results_md


def main():
    """Run all experiments sequentially."""
    print("\n" + "=" * 80)
    print("PORTFOLIO OPTIMIZATION EXPERIMENTS - FULL RUN")
    print("=" * 80)
    
    # Initialize results file
    initialize_results_md()
    
    # Log library versions
    versions = get_library_versions()
    versions_md = "## Environment\n\n"
    for lib, ver in versions.items():
        versions_md += f"- **{lib}**: {ver}\n"
    append_to_results_md(versions_md)
    
    # Track success/failure
    results = {}
    
    # Experiment 1
    print("\n" + "🔬" * 40)
    print("Running Experiment 1: Efficient Frontier Overfitting")
    print("🔬" * 40)
    try:
        from src.experiment_1 import run_experiment_1
        results['exp1'] = run_experiment_1()
        print("✅ Experiment 1 completed successfully")
    except Exception as e:
        print(f"❌ Experiment 1 failed: {e}")
        traceback.print_exc()
        results['exp1'] = {'error': str(e)}
    
    # Experiment 2
    print("\n" + "🔬" * 40)
    print("Running Experiment 2: Factor Model Prior Integration")
    print("🔬" * 40)
    try:
        from src.experiment_2 import run_experiment_2
        results['exp2'] = run_experiment_2()
        print("✅ Experiment 2 completed successfully")
    except Exception as e:
        print(f"❌ Experiment 2 failed: {e}")
        traceback.print_exc()
        results['exp2'] = {'error': str(e)}
    
    # Experiment 3
    print("\n" + "🔬" * 40)
    print("Running Experiment 3: Walk-Forward Stacking Ensemble")
    print("🔬" * 40)
    try:
        from src.experiment_3 import run_experiment_3
        results['exp3'] = run_experiment_3()
        print("✅ Experiment 3 completed successfully")
    except Exception as e:
        print(f"❌ Experiment 3 failed: {e}")
        traceback.print_exc()
        results['exp3'] = {'error': str(e)}
    
    # Experiment 4
    print("\n" + "🔬" * 40)
    print("Running Experiment 4: Cross-Validation Robustness")
    print("🔬" * 40)
    try:
        from src.experiment_4 import run_experiment_4
        results['exp4'] = run_experiment_4()
        print("✅ Experiment 4 completed successfully")
    except Exception as e:
        print(f"❌ Experiment 4 failed: {e}")
        traceback.print_exc()
        results['exp4'] = {'error': str(e)}
    
    # Summary
    print("\n" + "=" * 80)
    print("EXPERIMENTS SUMMARY")
    print("=" * 80)
    
    success_count = sum(1 for r in results.values() if 'error' not in r)
    total_count = len(results)
    
    for exp_name, result in results.items():
        if 'error' in result:
            print(f"❌ {exp_name}: FAILED - {result['error']}")
        else:
            print(f"✅ {exp_name}: SUCCESS")
    
    print(f"\n{success_count}/{total_count} experiments completed successfully")
    
    # Final summary to results
    summary_md = f"""## Experiments Summary

**Total Experiments**: {total_count}  
**Successful**: {success_count}  
**Failed**: {total_count - success_count}

"""
    
    for exp_name, result in results.items():
        if 'error' in result:
            summary_md += f"- ❌ **{exp_name}**: Failed\n"
        else:
            summary_md += f"- ✅ **{exp_name}**: Success\n"
    
    append_to_results_md(summary_md)
    
    print("\n" + "=" * 80)
    print("All results saved to results/RESULTS.md")
    print("Figures saved to results/figures/")
    print("=" * 80)
    
    return results


if __name__ == '__main__':
    main()
