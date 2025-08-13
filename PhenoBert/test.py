#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys


# Add the utils directory to the Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(current_dir, 'phenobert', 'utils')
sys.path.insert(0, utils_dir)

print(f"Current directory: {current_dir}")
print(f"Utils directory: {utils_dir}")

try:
 # Import api module
    print("\n Import api module...")
    from api import *
    print("✓ Successfully imported the API module")
    

# Test API functionality
    print("\n Test API functionality...")
    import nltk
    # nltk.download('averaged_perceptron_tagger_eng')
    
    text = "Patient shows signs of short stature and severe headache."
    print(f"Enter text: {text}")
    
    result = annotate_text(text)
    print(f"Comment results: {result}")
    
except Exception as e:
    print(f"✗ mistake: {e}")
    import traceback
    traceback.print_exc()
    
    print("\nIf you encounter a problem with the model file path, try running the GUI version:")
    print("python phenobert/utils/gui.py")