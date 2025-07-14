#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

# 添加utils目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(current_dir, 'phenobert', 'utils')
sys.path.insert(0, utils_dir)

print(f"当前目录: {current_dir}")
print(f"Utils目录: {utils_dir}")

try:
    # 导入api模块
    print("\n导入api模块...")
    from api import *
    print("✓ 成功导入api模块")
    
    # 测试API功能
    print("\n测试API功能...")
    import nltk
    # nltk.download('averaged_perceptron_tagger_eng')
    
    text = "Patient shows signs of short stature and severe headache."
    print(f"输入文本: {text}")
    
    result = annotate_text(text)
    print(f"注释结果: {result}")
    
except Exception as e:
    print(f"✗ 错误: {e}")
    import traceback
    traceback.print_exc()
    
    print("\n如果遇到模型文件路径问题，请尝试运行GUI版本:")
    print("python phenobert/utils/gui.py")