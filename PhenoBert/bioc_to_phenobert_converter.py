#!/usr/bin/env python3
# -*-coding: utf-8 -*-
"""
BioC to PhenoBERT data converter
Convert BioC format annotated data to training and inference data sets that PhenoBERT can use directly

Author: AI Assistant
Date: 2025-01-27
"""

import os
import xml.etree.ElementTree as ET
import re
from typing import List, Dict, Tuple, Set
import argparse
from pathlib import Path


class BioCConverter:
    """BioC format data converter"""
    
    def __init__(self, bioc_dir: str, output_dir: str):
        """
        Initialize the converter
        
        Args:
            bioc_dir: BioC data directory path
            output_dir: output directory path
        """
        self.bioc_dir = Path(bioc_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
# Statistics
        self.stats = {
            'total_files': 0,
            'training_samples': 0,
            'inference_files': 0,
            'unique_hpo_terms': set()
        }
    
    def extract_hpo_id_from_url(self, hpo_url: str) -> str:
        """
        Extract HPO ID from HPO URL
        
        Args:
            hpo_url: The full URL of the HPO term
            
        Returns:
            HPO ID (for example: HP:0004322)
        """
        if not hpo_url:
            return ""
        
# Match HP:XXXXXXXX format
        match = re.search(r'HP_\d+', hpo_url)
        if match:
            return f"HP:{match.group().split('_')[1]}"
        
        return ""
    
    def clean_text(self, text: str) -> str:
        """
        Clean text, remove HTML entities and special characters
        
        Args:
            text: original text
            
        Returns:
            Cleaned text
        """
# Replace HTML entity
        text = text.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
# Remove excess whitespace characters
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def parse_lwit_xml(self, xml_file: Path) -> List[Tuple[str, str]]:
        """
        Parses lwit.xml file and extract training data
        
        Args:
            xml_file: lwit.xml file path
            
        Returns:
            Training data list, each element is a tuple with (phrase, hpo_id)
        """
        training_data = []
        
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
# traverse all sentences
            for sentence in root.findall('.//sentence'):
# Get sentence text
                sentence_text = sentence.find('text')
                if sentence_text is None:
                    continue
                
                sentence_text = self.clean_text(sentence_text.text or "")
                
# traverse all annotations in a sentence
                for annotation in sentence.findall('annotation'):
# Check if it is a phenotypic comment
                    infons = annotation.findall('infon')
                    hpo_term = ""
                    annotation_type = ""
                    
                    for infon in infons:
                        key = infon.get('key', '')
                        if key == 'type':
                            annotation_type = infon.text or ""
                        elif key == 'HPOterm':
                            hpo_term = infon.text or ""
                    
# Only deal with phenotypic annotations and have HPO terms
                    if (annotation_type == "webanno.custom.Phenotypes" and 
                        hpo_term and "HP_" in hpo_term):
                        
# Get the commented text
                        annotation_text = annotation.find('text')
                        if annotation_text is not None:
                            phrase = self.clean_text(annotation_text.text or "")
                            hpo_id = self.extract_hpo_id_from_url(hpo_term)
                            
                            if phrase and hpo_id:
                                training_data.append((phrase, hpo_id))
                                self.stats['unique_hpo_terms'].add(hpo_id)
            
            print(f"Extracted {len(training_data)} training samples from {xml_file.name}")
            
        except Exception as e:
            print(f"Error occurred while parsing {xml_file}: {e}")
        
        return training_data
    
    def parse_initial_cas_xml(self, xml_file: Path) -> str:
        """
        Parses INITIAL_CAS.xml file and extracts the original text used for inference
        
        Args:
            xml_file: INITIAL_CAS.xml file path
            
        Returns:
            Complete text content
        """
        full_text = ""
        
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
# Extract text from all sentences
            sentences = root.findall('.//sentence/text')
            for sentence in sentences:
                if sentence.text:
                    sentence_text = self.clean_text(sentence.text)
                    full_text += sentence_text + " "
            
            full_text = full_text.strip()
            print(f"Extracted text of {len(full_text)} characters from {xml_file.name}")
            
        except Exception as e:
            print(f"Error occurred while parsing {xml_file}: {e}")
        
        return full_text
    
    def process_directory(self):
        """
        Process the entire BioC directory, generate training sets and inference data sets
        """
        print(f"Start processing of BioC directory: {self.bioc_dir}")
        
        all_training_data = []
        inference_files = []
        
# traverse all subdirectories
        for subdir in self.bioc_dir.iterdir():
            if not subdir.is_dir():
                continue
            
            self.stats['total_files'] += 1
            print(f"\nProcessing directory: {subdir.name}")

# Find lwit.xml file (training data)
            lwit_file = subdir / "lwit.xml"
            if lwit_file.exists():
                training_data = self.parse_lwit_xml(lwit_file)
                all_training_data.extend(training_data)
                self.stats['training_samples'] += len(training_data)
            
# Find INITIAL_CAS.xml file (inference data)
            initial_cas_file = subdir / "INITIAL_CAS.xml"
            if initial_cas_file.exists():
                text_content = self.parse_initial_cas_xml(initial_cas_file)
                if text_content:
                    inference_files.append((subdir.name, text_content))
                    self.stats['inference_files'] += 1
        
# Generate training set files
        self.generate_training_file(all_training_data)
        
# Generate inference dataset files
        self.generate_inference_files(inference_files)
        
# Print statistics
        self.print_statistics()
    
    def generate_training_file(self, training_data: List[Tuple[str, str]]):
        """
        Generate training set files
        
        Args:
            training_data: training data list
        """
        training_file = self.output_dir / "phenobert_training_data.txt"
        
# Deduplicate and sort
        unique_data = list(set(training_data))
        unique_data.sort(key=lambda x: x[1])  # 按HPO ID排序
        
        with open(training_file, 'w', encoding='utf-8') as f:
            for phrase, hpo_id in unique_data:
                f.write(f"{phrase}\t{hpo_id}\n")
        
        print(f"\nTraining set file generated: {training_file}")
        print(f"Contains {len(unique_data)} unique training samples")

    def generate_inference_files(self, inference_files: List[Tuple[str, str]]):
        """
        Generate inference dataset files

        Args:
            inference_files: inference file list, each element is (filename, text_content)
        """
        inference_dir = self.output_dir / "inference_data"
        inference_dir.mkdir(exist_ok=True)
        
        for filename, text_content in inference_files:
# Create the corresponding text file
            text_file = inference_dir / f"{filename}.txt"
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(text_content)

        print(f"\nInference dataset files generated: {inference_dir}")
        print(f"Contains {len(inference_files)} inference files")

    def print_statistics(self):
        """Print processing statistics"""
        print("\n" + "="*50)
        print("Processing statistics:")
        print(f"Total files processed: {self.stats['total_files']}")
        print(f"Training samples: {self.stats['training_samples']}")
        print(f"Inference files: {self.stats['inference_files']}")
        print(f"Unique HPO terms: {len(self.stats['unique_hpo_terms'])}")
        print("="*50)
        
# Save the list of HPO terms
        hpo_terms_file = self.output_dir / "unique_hpo_terms.txt"
        with open(hpo_terms_file, 'w', encoding='utf-8') as f:
            for hpo_id in sorted(self.stats['unique_hpo_terms']):
                f.write(f"{hpo_id}\n")

        print(f"Unique HPO terms list saved to: {hpo_terms_file}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='BioC to PhenoBERT data converter')
    parser.add_argument('--bioc_dir', type=str, required=True,
                       help='BioC data directory path')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory path')

    args = parser.parse_args()
    
# Check whether the input directory exists
    if not os.path.exists(args.bioc_dir):
        print(f"Error: Input directory does not exist: {args.bioc_dir}")
        return
    
# Create a converter and process data
    converter = BioCConverter(args.bioc_dir, args.output_dir)
    converter.process_directory()

    print(f"\nConversion completed! Output directory: {args.output_dir}")


if __name__ == "__main__":
# If there are no command line parameters, use the default path
    import sys
    if len(sys.argv) == 1:
# Use default paths -Fix Windows path format
        bioc_dir = r"D:\code\phenotypeCR_eval-main\Annotations_BioC"
        output_dir = r"D:\code\phenotypeCR_eval-main\phenobert_converted_data"

        print(f"Using default paths:")
        print(f"BioC directory: {bioc_dir}")
        print(f"Output directory: {output_dir}")

        converter = BioCConverter(bioc_dir, output_dir)
        converter.process_directory()
    else:
        main() 