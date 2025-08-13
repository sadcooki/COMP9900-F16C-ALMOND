#!/usr/bin/env python3
# -*-coding: utf-8 -*-
"""
PhenoBERT Inference Script -Simplified Version
Specifically used for phenotyping prediction of inference data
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
        
# Make predictions
        result = annotate_text(text)
        
        print(f"Predicted results:")
        print(result)
        
# Save to file (if specified)
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"Enter text:\n{text}\n\n")
                f.write(f" prediction result:\n{result}\n")
            print(f"The result has been saved to: {output_file}")
        
        return result
        
    except Exception as e:
        print(f"Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_from_inference_data(inference_data_dir, output_dir=None, max_files=None):
    """
    Predict files in inference data directory
    
    Args:
        inference_data_dir: inference data directory path
        output_dir: output directory path (optional)
        max_files: Maximum number of processed files (optional for testing)
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
# Get all inference files
    inference_files = glob.glob(os.path.join(inference_data_dir, "*.txt"))
    
    if max_files:
        inference_files = inference_files[:max_files]
    
    print(f"turn up {len(inference_files)} A reasoning file")
    
    results = []
    
    for i, file_path in enumerate(inference_files):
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
            
# Make predictions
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
            print(f"Processing files {file_path} An error occurred: {e}")
    
    return results

def create_prediction_report(results, output_file):
    """
    Create a forecast report
    
    Args:
        results: Prediction results list
        output_file: output file path
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PhenoBERT Inference Prediction Report\n")
        f.write("=" * 50 + "\n\n")
        
        for i, result in enumerate(results):
            f.write(f"sample {i+1}:\n")
            f.write(f"document: {result.get('file', 'N/A')}\n")
            f.write(f"enter: {result.get('text', 'N/A')}\n")
            if 'result' in result:
                f.write(f"Predicted results:\n{result['result']}\n")
            else:
                f.write("Prediction result: Prediction failed\n")
            f.write("-" * 50 + "\n\n")
    
    print(f"The forecast report has been saved to: {output_file}")

def main():
    """Main function"""
    print("PhenoBERT Reasoning scripts")
    print("=" * 60)
    
# Set path
    converted_data_dir = "../phenotypeCR_eval-main/phenobert_converted_data"
    inference_data_dir = os.path.join(converted_data_dir, "inference_data")
    output_dir = "prediction_results"
    
# Check if the path exists
    if not os.path.exists(inference_data_dir):
        print(f"Error: The inference data directory does not exist: {inference_data_dir}")
        return
    
# Create an output directory
    os.makedirs(output_dir, exist_ok=True)
    
# Ask about the number of files processed
    print("Please select the processing mode:")
    print("1. Test mode (process the first 5 files)")
    print("2. Complete mode (process all files)")
    print("3. Custom mode (specify the number of files)")
    
    try:
        choice = input("Enter to select (1/2/3): ").strip()
        
        if choice == "1":
            max_files = 5
            print("Select the test mode to process the first 5 files")
        elif choice == "2":
            max_files = None
            print("Select the full mode to process all files")
        elif choice == "3":
            max_files = int(input("Please enter the number of files to be processed: "))
            print(f"Select custom mode, and process {max_files} files before processing")
        else:
            print("Invalid selection, use test mode")
            max_files = 5
    except:
        print("Input error, use test mode")
        max_files = 5
    
# Predict the inference data
    print(f"\nBegin to predict inference data...")
    inference_results = predict_from_inference_data(inference_data_dir, output_dir, max_files)
    
# Create a reasoning result report
    print(f"\nCreate a reasoning result report...")
    report_file = os.path.join(output_dir, "inference_prediction_report.txt")
    create_prediction_report(inference_results, report_file)
    
# Example: Predicting custom text
    print(f"\nCustom text prediction example...")
    custom_text = "The patient presents with short stature, hearing loss, and facial dysmorphism."
    custom_result = predict_single_text(
        custom_text, 
        os.path.join(output_dir, "custom_prediction.txt")
    )
    
    print(f"\n{'='*60}")
    print("Inference prediction is completed！")
    print(f"The results are saved in: {output_dir}")
    print(f"Reasoning report: {report_file}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 