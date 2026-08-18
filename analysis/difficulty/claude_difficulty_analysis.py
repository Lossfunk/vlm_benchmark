import json
import pandas as pd
from collections import defaultdict

def calculate_average_difficulty(json_file="claude_difficulty.json"):
    """Calculate average difficulty scores for each dataset"""
    
    print(f"Loading data from {json_file}...")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    print(f"Total samples: {len(data)}\n")
    
    # Initialize data structures
    dataset_stats = defaultdict(lambda: {
        'base_scores': [],
        'final_scores': [],
        'count': 0
    })
    
    # Collect scores by dataset
    skipped_samples = defaultdict(lambda: {'base': 0, 'final': 0})
    
    for sample in data:
        dataset_name = sample.get('dataset_name', 'unknown')
        dataset_stats[dataset_name]['count'] += 1
        
        # Collect base difficulty score
        base_score = sample.get('base_difficulty_score')
        if base_score is not None and isinstance(base_score, (int, float)):
            dataset_stats[dataset_name]['base_scores'].append(base_score)
        else:
            skipped_samples[dataset_name]['base'] += 1
        
        # Collect final difficulty score
        final_score = sample.get('final_difficulty_score')
        if final_score is not None and isinstance(final_score, (int, float)):
            dataset_stats[dataset_name]['final_scores'].append(final_score)
        else:
            skipped_samples[dataset_name]['final'] += 1
    
    # Calculate averages and prepare results
    results = []
    
    print("="*80)
    print("AVERAGE DIFFICULTY SCORES BY DATASET")
    print("="*80)
    
    for dataset_name in sorted(dataset_stats.keys()):
        stats = dataset_stats[dataset_name]
        
        # Calculate averages
        base_avg = sum(stats['base_scores']) / len(stats['base_scores']) if stats['base_scores'] else None
        final_avg = sum(stats['final_scores']) / len(stats['final_scores']) if stats['final_scores'] else None
        
        result = {
            'dataset_name': dataset_name,
            'total_samples': stats['count'],
            'base_avg_difficulty': round(base_avg, 3) if base_avg is not None else None,
            'base_valid_samples': len(stats['base_scores']),
            'base_skipped': skipped_samples[dataset_name]['base'],
            'final_avg_difficulty': round(final_avg, 3) if final_avg is not None else None,
            'final_valid_samples': len(stats['final_scores']),
            'final_skipped': skipped_samples[dataset_name]['final']
        }
        results.append(result)
        
        # Print formatted output
        print(f"\nDataset: {dataset_name}")
        print(f"  Total Samples: {stats['count']}")
        print(f"  Base Question:")
        print(f"    - Average Difficulty: {base_avg:.3f}" if base_avg else "    - Average Difficulty: N/A")
        print(f"    - Valid Samples: {len(stats['base_scores'])}")
        if skipped_samples[dataset_name]['base'] > 0:
            print(f"    - Skipped (no valid score): {skipped_samples[dataset_name]['base']}")
        
        print(f"  Final Question:")
        print(f"    - Average Difficulty: {final_avg:.3f}" if final_avg else "    - Average Difficulty: N/A")
        print(f"    - Valid Samples: {len(stats['final_scores'])}")
        if skipped_samples[dataset_name]['final'] > 0:
            print(f"    - Skipped (no valid score): {skipped_samples[dataset_name]['final']}")
    
    # Overall statistics
    print("\n" + "="*80)
    print("OVERALL STATISTICS")
    print("="*80)
    
    all_base_scores = []
    all_final_scores = []
    for stats in dataset_stats.values():
        all_base_scores.extend(stats['base_scores'])
        all_final_scores.extend(stats['final_scores'])
    
    overall_base_avg = sum(all_base_scores) / len(all_base_scores) if all_base_scores else None
    overall_final_avg = sum(all_final_scores) / len(all_final_scores) if all_final_scores else None
    
    print(f"\nOverall Base Question Average: {overall_base_avg:.3f}" if overall_base_avg else "\nOverall Base Question Average: N/A")
    print(f"Overall Final Question Average: {overall_final_avg:.3f}" if overall_final_avg else "Overall Final Question Average: N/A")
    print(f"Total Valid Base Scores: {len(all_base_scores)}")
    print(f"Total Valid Final Scores: {len(all_final_scores)}")
    
    # Save to CSV
    df = pd.DataFrame(results)
    output_csv = "difficulty_scores_claude.csv"
    df.to_csv(output_csv, index=False)
    print(f"\n✓ Results saved to {output_csv}")
    
    # Also create a summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(f"\n{'Dataset':<30} {'Base Avg':<12} {'Final Avg':<12} {'Samples':<10}")
    print("-"*80)
    for result in results:
        base_str = f"{result['base_avg_difficulty']:.3f}" if result['base_avg_difficulty'] else "N/A"
        final_str = f"{result['final_avg_difficulty']:.3f}" if result['final_avg_difficulty'] else "N/A"
        print(f"{result['dataset_name']:<30} {base_str:<12} {final_str:<12} {result['total_samples']:<10}")
    
    return results

def calculate_difficulty_distribution(json_file="claude_difficulty.json"):
    """Calculate distribution of difficulty scores (1-5) for each dataset"""
    
    print(f"\n{'='*80}")
    print("DIFFICULTY SCORE DISTRIBUTION")
    print("="*80)
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Initialize distribution counters
    dataset_dist = defaultdict(lambda: {
        'base': {1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
        'final': {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    })
    
    # Count distributions
    for sample in data:
        dataset_name = sample.get('dataset_name', 'unknown')
        
        base_score = sample.get('base_difficulty_score')
        if base_score in [1, 2, 3, 4, 5]:
            dataset_dist[dataset_name]['base'][base_score] += 1
        
        final_score = sample.get('final_difficulty_score')
        if final_score in [1, 2, 3, 4, 5]:
            dataset_dist[dataset_name]['final'][final_score] += 1
    
    # Print distributions
    for dataset_name in sorted(dataset_dist.keys()):
        print(f"\n{dataset_name}:")
        
        print("  Base Question Distribution:")
        base_dist = dataset_dist[dataset_name]['base']
        base_total = sum(base_dist.values())
        for score in [1, 2, 3, 4, 5]:
            count = base_dist[score]
            percentage = (count / base_total * 100) if base_total > 0 else 0
            print(f"    Score {score}: {count:4d} ({percentage:5.1f}%)")
        
        print("  Final Question Distribution:")
        final_dist = dataset_dist[dataset_name]['final']
        final_total = sum(final_dist.values())
        for score in [1, 2, 3, 4, 5]:
            count = final_dist[score]
            percentage = (count / final_total * 100) if final_total > 0 else 0
            print(f"    Score {score}: {count:4d} ({percentage:5.1f}%)")

if __name__ == "__main__":
    try:
        # Calculate average difficulty scores
        results = calculate_average_difficulty()
        
        # Calculate difficulty distribution
        calculate_difficulty_distribution()
        
    except FileNotFoundError:
        print("❌ Error: claude_difficulty.json not found!")
        print("Please make sure the file exists in the current directory.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()