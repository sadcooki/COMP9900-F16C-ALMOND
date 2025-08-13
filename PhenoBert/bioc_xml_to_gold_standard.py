#!/usr/bin/env python3
# -*-coding: utf-8 -*-
"""
BioC XML batch to standard answer txt script
Batch convert all lwit.xml in the Annotations_BioC directory into standard answer txt and output to gold_standard directory.
Output format: Start position [TAB] End position [TAB] Fragment [TAB] HPO_ID
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

# Fix the path, use absolute path
current_dir = os.path.dirname(os.path.abspath(__file__))
BIOC_DIR = os.path.join(current_dir, '..', 'phenotypeCR_eval-main', 'Annotations_BioC')
OUTPUT_DIR = os.path.join(current_dir, '..', 'phenotypeCR_eval-main', 'phenobert_converted_data', 'gold_standard')

# Make sure the output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

def parse_bioc_lwit(xml_path):
    """Parses a single lwit.xml and returns a list of standard answers"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    results = []
    for ann in root.findall('.//annotation'):
# 取offset, length, text, HPOterm
        location = ann.find('location')
        text = ann.find('text').text if ann.find('text') is not None else ''
        hpo = None
        for infon in ann.findall('infon'):
            if infon.attrib.get('key') == 'HPOterm':
                hpo = infon.text
                break
        if location is not None and hpo:
            offset = int(location.attrib.get('offset', 0))
            length = int(location.attrib.get('length', 0))
            start = offset
            end = offset + length
            results.append((str(start), str(end), text, hpo))
    return results

def main():
    print(f'Input Directory: {BIOC_DIR}')
    print(f'Output directory: {OUTPUT_DIR}')
    
# Check whether the input directory exists
    if not os.path.exists(BIOC_DIR):
        print(f'Error: Input directory does not exist: {BIOC_DIR}')
        return
    
    count = 0
    for pmid_dir in Path(BIOC_DIR).iterdir():
        if pmid_dir.is_dir():
            lwit_path = pmid_dir / 'lwit.xml'
            if lwit_path.exists():
                try:
                    gold = parse_bioc_lwit(lwit_path)
                    if gold:
                        out_path = Path(OUTPUT_DIR) / f'{pmid_dir.name}.txt'
                        with open(out_path, 'w', encoding='utf-8') as f:
                            for item in gold:
                                f.write('\t'.join(item) + '\n')
                        print(f'Generated: {out_path} ({len(gold)} items)')
                        count += 1
                except Exception as e:
                    print(f'Error processing file {lwit_path}: {e}')

    print(f'All done, generated {count} standard answer txt files.')

if __name__ == '__main__':
    main() 