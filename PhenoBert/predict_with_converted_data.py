#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhenoBERT prediction using converted data
Shows how to use data from the phenobert_converted_data directory for prediction
"""

import os
import sys
import glob
from pathlib import Path
# Add phenobert path to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
phenobert_utils_path = os.path.join(current_dir, 'phenobert', 'utils')
sys.path.insert(0, phenobert_utils_path)

def predict_single_text(text, output_file=None):
    """
    Predicting individual texts
    
    Args:
        text: Enter text
        output_file: Output file path (optional)
    
    Returns:
        Predict result string
    """
    try:
        from api import annotate_text
        
        print(f"Enter text: {text[:100]}{'...' if len(text) > 100 else ''}")
        
        # Make a prediction
        result = annotate_text(text)
        
        print(f"Predicted results:")
        print(result)
        
        # Save to file (if specified)
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"Enter text:\n{text}\n\n")
                f.write(f"Predicted results:\n{result}\n")
            print(f"The result has been saved to: {output_file}")
        
        return result
        
    except Exception as e:
        print(f"Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_from_inference_data(inference_data_dir, output_dir=None):
    """
    Predict all files in the inference data directory
    
    Args:
        inference_data_dir: inference data directory path
        output_dir: output directory path (optional)
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # Get all inference files
    inference_files = glob.glob(os.path.join(inference_data_dir, "*.txt"))
    
    print(f"turn up {len(inference_files)} A reasoning file")
    
    results = []
    for i, file_path in enumerate(inference_files[:5]):
    #for i, file_path in enumerate(inference_files):
        print(f"\n{'='*60}")
        print(f"Processing files {i+1}/{len(inference_files)}: {os.path.basename(file_path)}")
        print(f"{'='*60}")
        
        try:
            # Read text
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
            
            if not text:
                print("File is empty, skip")
                continue
            
            # Make a prediction
            result = predict_single_text(text)
            
            if result:
                results.append({
                    'file': os.path.basename(file_path),
                    'text': text[:200] + '...' if len(text) > 200 else text,
                    'result': result
                })
                
                # Save single file results
                if output_dir:
                    output_file = os.path.join(output_dir, f"prediction_{os.path.basename(file_path)}")
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(f"document: {os.path.basename(file_path)}\n")
                        f.write(f"Enter text:\n{text}\n\n")
                        f.write(f"Predicted results:\n{result}\n")
        
        except Exception as e:
            print(f"An error occurred while processing file {file_path}: {e}")
    
    return results

def batch_predict_from_training_data(training_data_file, num_samples=10):
    """
    Extract phrases from training data for batch prediction (for validation)
    
    Args:
        training_data_file: training data file path
        num_samples: predict sample count
    """
    print(f"\n{'='*60}")
    print("Extract phrases from training data for batch prediction verification")
    print(f"{'='*60}")
    
    try:
        with open(training_data_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        print(f"Training data contains {len(lines)} samples")
        
        # Randomly select some samples for prediction
        import random
        selected_lines = random.sample(lines, min(num_samples, len(lines)))
        
        results = []
        
        for i, line in enumerate(selected_lines):
            line = line.strip()
            if '\t' in line:
                phrase, hpo_id = line.split('\t', 1)
                
                print(f"\nSample {i+1}:")
                print(f"phrase: {phrase}")
                print(f"Real HPO: {hpo_id}")
                
                # Make a prediction
                result = predict_single_text(phrase)
                
                if result:
                    results.append({
                        'phrase': phrase,
                        'true_hpo': hpo_id,
                        'prediction': result
                    })
        
        return results
        
    except Exception as e:
        print(f"Bulk prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return []

def create_prediction_report(results, output_file):
    """
    Create a forecast report
    
    Args:
        results: Prediction results list
        output_file: output file path
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PhenoBERT Forecast Report\n")
        f.write("=" *50 + "\n\n")
        
        for i, result in enumerate(results):
            f.write(f"sample {i+1}:\n")
            f.write(f"document: {result.get('file', 'N/A')}\n")
            f.write(f"enter: {result.get('text', result.get('phrase', 'N/A'))}\n")
            if 'true_hpo' in result:
                f.write(f"Real HPO: {result['true_hpo']}\n")
            if 'result' in result:
                f.write(f"Predicted results:\n{result['result']}\n")
            elif 'prediction' in result:
                f.write(f"Predicted results:\n{result['prediction']}\n")
            else:
                f.write("Predicted results: Prediction failed\n")
            f.write("-" * 50 + "\n\n")
    
    print(f"The forecast report has been saved to: {output_file}")

def main():
    """Main function"""
    print("PhenoBERT Prediction script")
    print("=" * 60)
    
    # Set path
    converted_data_dir = "../phenotypeCR_eval-main/phenobert_converted_data"
    inference_data_dir = os.path.join(converted_data_dir, "inference_data")
    training_data_file = os.path.join(converted_data_dir, "phenobert_training_data.txt")
    output_dir = "prediction_results"
    
    # Check if the path exists
    if not os.path.exists(inference_data_dir):
        print(f"Error: The inference data directory does not exist: {inference_data_dir}")
        return
    
    if not os.path.exists(training_data_file):
        print(f"Error: The training data file does not exist: {training_data_file}")
        return
    
    # Create an output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Predicting inference data (main task)
    print("\n1. Predicting inference data")
    inference_results = predict_from_inference_data(inference_data_dir, output_dir)
    
    # 2. Create a reasoning result report
    print("\n2. Create a reasoning result report")
    report_file = os.path.join(output_dir, "inference_prediction_report.txt")
    create_prediction_report(inference_results, report_file)
    
    # 3. Example: Predicting custom text
    print("\n3. Custom text prediction example")
    custom_text = "The patient presents with short stature, hearing loss, and facial dysmorphism."
    custom_result = predict_single_text(
        custom_text, 
        os.path.join(output_dir, "custom_prediction.txt")
    )
    
    # 4. Skip verification mode (default off)
    print("\n4. Verification mode has been skipped (default off)")
    print("To verify model performance, use the evaluate_performance.py script")
    
    print(f"\n{'='*60}")
    print("Prediction is complete!")
    print(f"The results are saved in: {output_dir}")
    print(f"Reasoning report: {report_file}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 