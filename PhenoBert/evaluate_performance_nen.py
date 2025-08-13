#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhenoBERT NEN Evaluation Script (English version)
- Compares prediction vs. gold standard by HPO ID (de-duplicated for metrics)
- Lists mismatches (False Positives / False Negatives) per record as:
    start<TAB>end<TAB>text_span<TAB>HPO_ID<TAB>1.00
- Writes a detailed English report when --output is provided
"""

import os
import glob
import argparse


def load_annotations(file_path):
    """
    Load an annotation file and return a list of annotations (duplicates allowed).
    Expected format per line:
        start<TAB>end<TAB>text_span<TAB>HPO_ID
    """
    annotations = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or '\t' not in line:
                    continue
                parts = line.split('\t')
                if len(parts) < 4:
                    continue

                # Parse fields
                try:
                    start = int(parts[0])
                    end = int(parts[1])
                except ValueError:
                    # If start/end are not integers, skip the line gracefully
                    continue
                phenotype = parts[2]
                hpo_id = parts[3].strip()

                # Normalize HPO ID to HP_XXXXXX format when possible
                if hpo_id:
                    # If it's a URL, keep only the last segment
                    if hpo_id.startswith('http'):
                        hpo_id = hpo_id.rstrip('/').split('/')[-1]
                    # Convert HP:XXXXXX to HP_XXXXXX
                    if hpo_id.startswith('HP:'):
                        hpo_id = hpo_id.replace('HP:', 'HP_')

                annotations.append({
                    'start': start,
                    'end': end,
                    'phenotype': phenotype,
                    'hpo_id': hpo_id
                })
    except Exception as e:
        print(f"Error while loading file {file_path}: {e}")
    return annotations


def _to_id_set(annotations):
    """
    Convert annotations to a set of HPO IDs for comparison.
    Empty or None HPO IDs are ignored.
    """
    s = set()
    for ann in annotations:
        hid = ann.get('hpo_id')
        if hid:
            s.add(hid)
    return s


def _collect_mismatch_records(gold_annotations, pred_annotations):
    """
    Collect mismatch records with positions as lines:
      start<TAB>end<TAB>text_span<TAB>HPO_ID<TAB>1.00

    FP: predicted records whose HPO_ID is NOT in gold HPO ID set
    FN: gold records whose HPO_ID is NOT in predicted HPO ID set

    Records are de-duplicated by (start, end, text, HPO_ID) and sorted.
    """
    gold_id_set = _to_id_set(gold_annotations)
    pred_id_set = _to_id_set(pred_annotations)

    fp_recs = set()
    for ann in pred_annotations:
        hid = ann.get('hpo_id')
        if hid and hid not in gold_id_set:
            rec = (ann.get('start', -1), ann.get('end', -1),
                   ann.get('phenotype', ''), hid, '1.00')
            fp_recs.add(rec)

    fn_recs = set()
    for ann in gold_annotations:
        hid = ann.get('hpo_id')
        if hid and hid not in pred_id_set:
            rec = (ann.get('start', -1), ann.get('end', -1),
                   ann.get('phenotype', ''), hid, '1.00')
            fn_recs.add(rec)

    # Sort for stable display: by HPO_ID, then start, then end, then text
    fp_sorted = sorted(fp_recs, key=lambda x: (x[3], x[0], x[1], x[2]))
    fn_sorted = sorted(fn_recs, key=lambda x: (x[3], x[0], x[1], x[2]))
    return fp_sorted, fn_sorted


def calculate_metrics(gold_annotations, pred_annotations):
    """
    Calculate metrics and collect mismatches.
    Metrics are based on de-duplicated HPO IDs.
    Mismatches are listed as records with (start, end, text, HPO_ID, 1.00).
    """
    gold_set = _to_id_set(gold_annotations)
    pred_set = _to_id_set(pred_annotations)

    tp = len(gold_set & pred_set)
    fp_ids = pred_set - gold_set
    fn_ids = gold_set - pred_set
    fp = len(fp_ids)
    fn = len(fn_ids)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Collect mismatches as records for display/reporting
    fp_items, fn_items = _collect_mismatch_records(gold_annotations, pred_annotations)

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'gold_total': len(gold_annotations),     # raw count (with duplicates)
        'pred_total': len(pred_annotations),     # raw count (with duplicates)
        'gold_unique_terms': len(gold_set),      # unique HPO IDs
        'pred_unique_terms': len(pred_set),      # unique HPO IDs
        'fp_items': fp_items,                    # list[(start, end, text, HPO_ID, '1.00')]
        'fn_items': fn_items                     # list[(start, end, text, HPO_ID, '1.00')]
    }


def evaluate_single_file(gold_file, pred_file):
    """
    Evaluate one gold vs one prediction file.
    """
    gold_annotations = load_annotations(gold_file)
    pred_annotations = load_annotations(pred_file)

    metrics = calculate_metrics(gold_annotations, pred_annotations)

    return {
        'file': os.path.basename(gold_file),
        'gold_count': len(gold_annotations),
        'pred_count': len(pred_annotations),
        **metrics
    }


def batch_evaluate(gold_dir, pred_dir, output_file=None):
    """
    Evaluate all files in a directory (matching by file name).
    """
    print("Starting batch evaluation...")
    print(f"Gold standard directory: {gold_dir}")
    print(f"Prediction directory:     {pred_dir}")

    gold_files = glob.glob(os.path.join(gold_dir, "*.txt"))
    if not gold_files:
        print(f"Error: No gold standard files found in {gold_dir}")
        return

    print(f"Found {len(gold_files)} gold standard files\n")

    results = []
    total_tp = total_fp = total_fn = 0

    for gold_file in gold_files:
        filename = os.path.basename(gold_file)
        pred_file = os.path.join(pred_dir, filename)

        if os.path.exists(pred_file):
            result = evaluate_single_file(gold_file, pred_file)
            results.append(result)

            total_tp += result['tp']
            total_fp += result['fp']
            total_fn += result['fn']

            print(f"File: {filename}")
            print(f"  Gold annotations: {result['gold_count']} (Unique HPO IDs: {result['gold_unique_terms']})")
            print(f"  Predictions:      {result['pred_count']} (Unique HPO IDs: {result['pred_unique_terms']})")
            print(f"  Precision: {result['precision']:.3f}")
            print(f"  Recall:    {result['recall']:.3f}")
            print(f"  F1-score:  {result['f1']:.3f}")

            # Show mismatches (each line with position)
            if result['fp'] > 0:
                print(f"  False Positives (predicted but not in gold) [{result['fp']} HPO IDs]:")
                for start, end, text, hid, score in result['fp_items']:
                    print(f"    {start}\t{end}\t{text}\t{hid}\t{score}")
            if result['fn'] > 0:
                print(f"  False Negatives (in gold but not predicted) [{result['fn']} HPO IDs]:")
                for start, end, text, hid, score in result['fn_items']:
                    print(f"    {start}\t{end}\t{text}\t{hid}\t{score}")
            print()
        else:
            print(f"Warning: No prediction file found for {filename}")

    # Overall metrics
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = (
        2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if (overall_precision + overall_recall) > 0 else 0.0
    )

    print("=" * 60)
    print("Overall Performance Metrics:")
    print(f"Total TP: {total_tp}")
    print(f"Total FP: {total_fp}")
    print(f"Total FN: {total_fn}")
    print(f"Overall Precision: {overall_precision:.3f}")
    print(f"Overall Recall:    {overall_recall:.3f}")
    print(f"Overall F1-score:  {overall_f1:.3f}")
    print("=" * 60)

    if output_file:
        save_detailed_results(
            results,
            output_file,
            {
                'total_tp': total_tp,
                'total_fp': total_fp,
                'total_fn': total_fn,
                'overall_precision': overall_precision,
                'overall_recall': overall_recall,
                'overall_f1': overall_f1
            }
        )

    return {
        'total_tp': total_tp,
        'total_fp': total_fp,
        'total_fn': total_fn,
        'overall_precision': overall_precision,
        'overall_recall': overall_recall,
        'overall_f1': overall_f1,
        'detailed_results': results
    }


def save_detailed_results(results, output_file, overall_metrics):
    """
    Save a detailed evaluation report in English.
    Includes per-file metrics and lists of mismatch records with positions.
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PhenoBERT NEN Evaluation Report\n")
        f.write("=" * 50 + "\n\n")

        # Overall
        f.write("Overall Performance Metrics:\n")
        f.write(f"Total TP: {overall_metrics['total_tp']}\n")
        f.write(f"Total FP: {overall_metrics['total_fp']}\n")
        f.write(f"Total FN: {overall_metrics['total_fn']}\n")
        f.write(f"Overall Precision: {overall_metrics['overall_precision']:.3f}\n")
        f.write(f"Overall Recall: {overall_metrics['overall_recall']:.3f}\n")
        f.write(f"Overall F1-score: {overall_metrics['overall_f1']:.3f}\n\n")

        # Per-file details
        f.write("Per-file Details:\n")
        f.write("-" * 50 + "\n")
        for r in results:
            f.write(f"File: {r['file']}\n")
            f.write(f"  Gold annotations: {r['gold_count']} (Unique HPO IDs: {r['gold_unique_terms']})\n")
            f.write(f"  Predictions:      {r['pred_count']} (Unique HPO IDs: {r['pred_unique_terms']})\n")
            f.write(f"  TP: {r['tp']}, FP: {r['fp']}, FN: {r['fn']}\n")
            f.write(f"  Precision: {r['precision']:.3f}\n")
            f.write(f"  Recall:    {r['recall']:.3f}\n")
            f.write(f"  F1-score:  {r['f1']:.3f}\n")

            # Mismatch records with positions
            if r['fp'] > 0:
                f.write(f"  False Positives (predicted but not in gold) [{r['fp']} HPO IDs]:\n")
                for start, end, text, hid, score in r['fp_items']:
                    f.write(f"    {start}\t{end}\t{text}\t{hid}\t{score}\n")
            if r['fn'] > 0:
                f.write(f"  False Negatives (in gold but not predicted) [{r['fn']} HPO IDs]:\n")
                for start, end, text, hid, score in r['fn_items']:
                    f.write(f"    {start}\t{end}\t{text}\t{hid}\t{score}\n")
            f.write("\n")

    print(f"Detailed report saved to: {output_file}")


def main():
    """Entry point"""
    parser = argparse.ArgumentParser(description='PhenoBERT NEN Evaluation (English Output with positions)')
    parser.add_argument(
        '--gold_dir',
        default=r'F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\result\gold_standard',
        help='Directory of gold standard .txt files'
    )
    parser.add_argument(
        '--pred_dir',
        default=r'F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\output\nen_output_change',
        help='Directory of prediction .txt files'
    )
    parser.add_argument(
        '--output',
        default=r'F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\result\nen\evaluation_report_nen_change4.txt',
        help='Path to save the evaluation report'
    )

    args = parser.parse_args()

    # Sanity checks
    if not os.path.exists(args.gold_dir):
        print(f"Error: Gold standard directory does not exist: {args.gold_dir}")
        return

    if not os.path.exists(args.pred_dir):
        print(f"Error: Prediction directory does not exist: {args.pred_dir}")
        return

    # Run batch evaluation
    results = batch_evaluate(args.gold_dir, args.pred_dir, args.output)

    if results:
        print(f"\nEvaluation complete! Detailed report saved to: {args.output}")


if __name__ == "__main__":
    main()
