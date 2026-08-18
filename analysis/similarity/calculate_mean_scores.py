import os
import json
import csv
from pathlib import Path

# Directory holding the per-variant similarity result JSONs.
# Override with the SIMILARITY_RESULTS_DIR env var; defaults to ./results
# next to this script.
results_dir = Path(os.environ.get(
    "SIMILARITY_RESULTS_DIR",
    Path(__file__).resolve().parent / "results",
))

# Define the files to process
files = {
    "similarity_results": "similarity_results.json",
    "subquestions_similarity_results": "subquestions_similarity_results.json",
    "new_subquestions_similarity_results": "new_subquestions_similarity_results.json",
    "direct_similarity_results": "direct_similarity_results.json",
}

# Results storage
summary_data = []

for file_key, file_name in files.items():
    file_path = results_dir / file_name
    print(f"\nProcessing {file_name}...")

    # Load the JSON file
    with open(file_path, 'r') as f:
        data = json.load(f)

    total_samples = len(data)
    valid_scores = []
    error_count = 0
    no_subquestions_count = 0

    # Process each sample
    for sample in data:
        # Check for error in similarity_response
        if 'similarity_response' in sample:
            response = str(sample['similarity_response'])

            # Check if it's an error
            if '[Error occurred]' in response or 'ERROR' in response.upper():
                error_count += 1
                continue

            # For subquestions files, also check if subquestions exist
            if 'subquestions' in file_key:
                # Check if subquestions are present and not empty
                subq_field = 'subquestions' if 'subquestions' in sample else 'new_subquestions'
                if subq_field in sample:
                    subquestions = sample.get(subq_field, [])
                    if not subquestions or len(subquestions) == 0:
                        no_subquestions_count += 1
                        continue

            # Try to extract the similarity score
            try:
                # Check if similarity_score field exists
                if 'similarity_score' in sample:
                    score = float(sample['similarity_score'])
                    valid_scores.append(score)
                else:
                    # Try to parse from similarity_response
                    score = float(response)
                    valid_scores.append(score)
            except (ValueError, TypeError):
                error_count += 1
                continue

    # Calculate statistics
    valid_count = len(valid_scores)
    mean_score = sum(valid_scores) / valid_count if valid_count > 0 else 0

    # Store results
    result = {
        'File': file_name,
        'Total Samples': total_samples,
        'Valid Samples (with scores)': valid_count,
        'Samples with Errors': error_count,
        'Samples without Subquestions': no_subquestions_count if 'subquestions' in file_key else 'N/A',
        'Mean Similarity Score': round(mean_score, 4),
        'Sum of Valid Scores': round(sum(valid_scores), 2)
    }

    summary_data.append(result)

    # Print summary for this file
    print(f"  Total samples: {total_samples}")
    print(f"  Valid samples with scores: {valid_count}")
    print(f"  Samples with errors: {error_count}")
    if 'subquestions' in file_key:
        print(f"  Samples without subquestions: {no_subquestions_count}")
    print(f"  Mean similarity score: {mean_score:.4f}")
    print(f"  Sum of valid scores: {sum(valid_scores):.2f}")

# Save to CSV
output_csv = results_dir / "similarity_scores_summary.csv"
with open(output_csv, 'w', newline='') as f:
    if summary_data:
        fieldnames = summary_data[0].keys()
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_data)

print(f"\n{'='*80}")
print("Summary saved to:", output_csv)
print(f"{'='*80}\n")

# Print table
if summary_data:
    headers = list(summary_data[0].keys())

    # Calculate column widths
    col_widths = {h: len(str(h)) for h in headers}
    for row in summary_data:
        for h in headers:
            col_widths[h] = max(col_widths[h], len(str(row[h])))

    # Print header
    header_line = " | ".join(str(h).ljust(col_widths[h]) for h in headers)
    print(header_line)
    print("-" * len(header_line))

    # Print rows
    for row in summary_data:
        row_line = " | ".join(str(row[h]).ljust(col_widths[h]) for h in headers)
        print(row_line)
