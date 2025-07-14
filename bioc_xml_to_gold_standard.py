#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BioC XML 批量转标准答案txt脚本
将Annotations_BioC目录下所有lwit.xml批量转换为标准答案txt，输出到gold_standard目录。
输出格式：起始位置[TAB]结束位置[TAB]片段[TAB]HPO_ID
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

# 修正路径，使用绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))
BIOC_DIR = os.path.join(current_dir, '..', 'phenotypeCR_eval-main', 'Annotations_BioC')
OUTPUT_DIR = os.path.join(current_dir, '..', 'phenotypeCR_eval-main', 'phenobert_converted_data', 'gold_standard')

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

def parse_bioc_lwit(xml_path):
    """解析单个lwit.xml，返回标准答案列表"""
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
    print(f'遍历目录: {BIOC_DIR}')
    print(f'输出目录: {OUTPUT_DIR}')
    
    # 检查输入目录是否存在
    if not os.path.exists(BIOC_DIR):
        print(f'错误: 输入目录不存在: {BIOC_DIR}')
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
                        print(f'已生成: {out_path} ({len(gold)}条)')
                        count += 1
                except Exception as e:
                    print(f'处理文件 {lwit_path} 时出错: {e}')
    
    print(f'全部完成，共生成 {count} 个标准答案txt文件。')

if __name__ == '__main__':
    main() 