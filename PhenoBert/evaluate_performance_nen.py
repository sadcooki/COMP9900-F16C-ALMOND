#!/usr/bin/env python3
# -*-coding: utf-8 -*-
"""
PhenoBERT Performance Evaluation Script
Automatically compare the prediction results and standard answers, calculate indicators such as accuracy, recall, and F1 score.
"""

import os
import glob
from pathlib import Path
import argparse

def load_annotations(file_path):
    """
    Load the comment file and return the comment list (repeat repetition allowed)
    Format: Start position [TAB] End position [TAB] Fragment [TAB] HPO_ID
    """
    annotations = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and '\t' in line:
                    parts = line.split('\t')
                    if len(parts) >= 4:
# Extract the start position, end position, phenotypic terminology, HPO_ID
                        start = int(parts[0])
                        end = int(parts[1])
                        phenotype = parts[2]
                        hpo_id = parts[3]
# Added: Unified HPO_ID format is HP_000XXXX
                        if hpo_id:
# Only the last paragraph of the URL is retained
                            if hpo_id.startswith('http'):
                                hpo_id = hpo_id.rstrip('/').split('/')[-1]
# colon to underline
                            if hpo_id.startswith('HP:'):
                                hpo_id = hpo_id.replace('HP:', 'HP_')
# Save the complete comment information
                        annotations.append({
                            'start': start,
                            'end': end,
                            'phenotype': phenotype,
                            'hpo_id': hpo_id
                        })
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
    return annotations

def calculate_metrics(gold_annotations, pred_annotations):
    """
    Calculate performance indicators, use only phenotypic terms to judge the correctness, and do not consider HPO_ID
    """
# Convert comments to comparable formats
    gold_set = set()
    pred_set = set()
    
# Processing standard answer: Only use hpo_id as the judgment standard
    for ann in gold_annotations:
        key = ann['hpo_id']
        gold_set.add(key)
    
# Process prediction results: only use hpo_id as the judgment criteria
    for ann in pred_annotations:
        key = ann['hpo_id']
        pred_set.add(key)
    
# Calculate TP, FP, FN
    tp = len(gold_set & pred_set)  # True positive: phenotypic term matching
    fp = len(pred_set - gold_set)  # False positive: There are predictions but no standard answers
    fn = len(gold_set - pred_set)  # False negative: There are standard answers but no predictions
    
# Calculate indicators
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'gold_total': len(gold_annotations),  # Original quantity (including duplicates)
        'pred_total': len(pred_annotations),  # Original quantity (including duplicates)
        'gold_unique_terms': len(gold_set),   # Number of terms after deduplication
        'pred_unique_terms': len(pred_set)    # Number of terms after deduplication
    }

def evaluate_single_file(gold_file, pred_file):
    """
    Evaluate the performance of a single file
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
    Batch evaluation of all documents
    """
    print(f"Start batch evaluation...")
    print(f"Standard Answer Directory: {gold_dir}")
    print(f"Predict result directory: {pred_dir}")
    
# Get all standard answer files
    gold_files = glob.glob(os.path.join(gold_dir, "*.txt"))
    
    if not gold_files:
        print(f"Error: Standard answer file not found in {gold_dir}")
        return
    
    print(f"Finish {len(gold_files)} standard answer files")
    
    results = []
    total_tp = total_fp = total_fn = 0
    
    for gold_file in gold_files:
# Construct the corresponding predicted file path
        filename = os.path.basename(gold_file)
        pred_file = os.path.join(pred_dir, f"prediction_{filename}")
        
        if os.path.exists(pred_file):
            result = evaluate_single_file(gold_file, pred_file)
            results.append(result)
            
#Accumulated total number
            total_tp += result['tp']
            total_fp += result['fp']
            total_fn += result['fn']
            
            print(f"file: {filename}")
            print(f" Standard answer: {result['gold_count']} comments (including {result['gold_unique_terms']} unique phenotypic terms)")
            print(f" Prediction: {result['pred_count']} comments (including {result['pred_unique_terms']} unique phenotypic terms)")
            print(f" Accuracy: {result['precision']:.3f}")
            print(f" recall: {result['recall']:.3f}")
            print(f" F1 score: {result['f1']:.3f}")
            print()
        else:
            print(f"Warning: The corresponding prediction file {pred_file} was not found")

# Calculate overall indicators
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0.0
    
# Output overall results
    print("=" * 60)
    print("Overall Performance Indicators:")
    print(f"Total TP: {total_tp}")
    print(f"Total FP: {total_fp}")
    print(f"Total FN: {total_fn}")
    print(f"Overall Accuracy: {overall_precision:.3f}")
    print(f"Overall recall: {overall_recall:.3f}")
    print(f"总体F1分数: {overall_f1:.3f}")
    print("=" * 60)
    
# Save detailed results
    if output_file:
        save_detailed_results(results, output_file, {
            'total_tp': total_tp,
            'total_fp': total_fp,
            'total_fn': total_fn,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1
        })
    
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
    Save detailed evaluation results
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PhenoBERT Performance Evaluation Report\n")
        f.write("=" * 50 + "\n\n")
        
# Overall indicators
        f.write("Overall Performance Indicators:\n")
        f.write(f"Total TP: {overall_metrics['total_tp']}\n")
        f.write(f"Total FP: {overall_metrics['total_fp']}\n")
        f.write(f"Total FN: {overall_metrics['total_fn']}\n")
        f.write(f"Overall Accuracy: {overall_metrics['overall_precision']:.3f}\n")
        f.write(f"Overall recall: {overall_metrics['overall_recall']:.3f}\n")
        f.write(f"Overall F1 score: {overall_metrics['overall_f1']:.3f}\n\n")

# Detailed results
        f.write("Detailed Results:\n")
        f.write("-" * 50 + "\n")
        for result in results:
            f.write(f"File: {result['file']}\n")
            f.write(f"  Gold Count: {result['gold_count']} comments (including {result['gold_unique_terms']} unique terms)\n")
            f.write(f"  Pred Count: {result['pred_count']} comments (including {result['pred_unique_terms']} unique terms)\n")
            f.write(f"  TP: {result['tp']}, FP: {result['fp']}, FN: {result['fn']}\n")
            f.write(f"  Precision: {result['precision']:.3f}\n")
            f.write(f"  Recall: {result['recall']:.3f}\n")
            f.write(f"  F1 score: {result['f1']:.3f}\n\n")

    print(f"Detailed results saved to: {output_file}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='PhenoBERT Performance Evaluation')
    parser.add_argument('--gold_dir', default='../phenotypeCR_eval-main/phenobert_converted_data/gold_standard',
                       help='Gold standard directory')
    parser.add_argument('--pred_dir', default='prediction_results',
                       help='Prediction results directory')
    parser.add_argument('--output', default='evaluation_report_nen.txt',
                       help='Output report file')

    args = parser.parse_args()
    
# Check whether the directory exists
    if not os.path.exists(args.gold_dir):
        print(f"Error: Gold standard directory does not exist: {args.gold_dir}")
        return
    
    if not os.path.exists(args.pred_dir):
        print(f"Error: Prediction results directory does not exist: {args.pred_dir}")
        return
    
# Perform batch evaluation
    results = batch_evaluate(args.gold_dir, args.pred_dir, args.output)
    
    if results:
        print(f"\nEvaluation completed! Detailed report saved to: {args.output}")

if __name__ == "__main__":
    main() 