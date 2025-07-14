#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BioC到PhenoBERT数据转换器
将BioC格式的标注数据转换为PhenoBERT可以直接使用的训练集和推理数据集

作者: AI Assistant
日期: 2025-01-27
"""

import os
import xml.etree.ElementTree as ET
import re
from typing import List, Dict, Tuple, Set
import argparse
from pathlib import Path


class BioCConverter:
    """BioC格式数据转换器"""
    
    def __init__(self, bioc_dir: str, output_dir: str):
        """
        初始化转换器
        
        Args:
            bioc_dir: BioC数据目录路径
            output_dir: 输出目录路径
        """
        self.bioc_dir = Path(bioc_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 统计信息
        self.stats = {
            'total_files': 0,
            'training_samples': 0,
            'inference_files': 0,
            'unique_hpo_terms': set()
        }
    
    def extract_hpo_id_from_url(self, hpo_url: str) -> str:
        """
        从HPO URL中提取HPO ID
        
        Args:
            hpo_url: HPO术语的完整URL
            
        Returns:
            HPO ID (例如: HP:0004322)
        """
        if not hpo_url:
            return ""
        
        # 匹配HP:XXXXXXXX格式
        match = re.search(r'HP_\d+', hpo_url)
        if match:
            return f"HP:{match.group().split('_')[1]}"
        
        return ""
    
    def clean_text(self, text: str) -> str:
        """
        清理文本，去除HTML实体和特殊字符
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 替换HTML实体
        text = text.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
        # 去除多余的空白字符
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def parse_lwit_xml(self, xml_file: Path) -> List[Tuple[str, str]]:
        """
        解析lwit.xml文件，提取训练数据
        
        Args:
            xml_file: lwit.xml文件路径
            
        Returns:
            训练数据列表，每个元素为(phrase, hpo_id)的元组
        """
        training_data = []
        
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # 遍历所有sentence
            for sentence in root.findall('.//sentence'):
                # 获取句子文本
                sentence_text = sentence.find('text')
                if sentence_text is None:
                    continue
                
                sentence_text = self.clean_text(sentence_text.text or "")
                
                # 遍历句子中的所有annotation
                for annotation in sentence.findall('annotation'):
                    # 检查是否为表型注释
                    infons = annotation.findall('infon')
                    hpo_term = ""
                    annotation_type = ""
                    
                    for infon in infons:
                        key = infon.get('key', '')
                        if key == 'type':
                            annotation_type = infon.text or ""
                        elif key == 'HPOterm':
                            hpo_term = infon.text or ""
                    
                    # 只处理表型注释且有HPO术语的
                    if (annotation_type == "webanno.custom.Phenotypes" and 
                        hpo_term and "HP_" in hpo_term):
                        
                        # 获取注释的文本
                        annotation_text = annotation.find('text')
                        if annotation_text is not None:
                            phrase = self.clean_text(annotation_text.text or "")
                            hpo_id = self.extract_hpo_id_from_url(hpo_term)
                            
                            if phrase and hpo_id:
                                training_data.append((phrase, hpo_id))
                                self.stats['unique_hpo_terms'].add(hpo_id)
            
            print(f"从 {xml_file.name} 提取了 {len(training_data)} 个训练样本")
            
        except Exception as e:
            print(f"解析 {xml_file} 时出错: {e}")
        
        return training_data
    
    def parse_initial_cas_xml(self, xml_file: Path) -> str:
        """
        解析INITIAL_CAS.xml文件，提取推理用的原始文本
        
        Args:
            xml_file: INITIAL_CAS.xml文件路径
            
        Returns:
            完整的文本内容
        """
        full_text = ""
        
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # 提取所有句子的文本
            sentences = root.findall('.//sentence/text')
            for sentence in sentences:
                if sentence.text:
                    sentence_text = self.clean_text(sentence.text)
                    full_text += sentence_text + " "
            
            full_text = full_text.strip()
            print(f"从 {xml_file.name} 提取了 {len(full_text)} 个字符的文本")
            
        except Exception as e:
            print(f"解析 {xml_file} 时出错: {e}")
        
        return full_text
    
    def process_directory(self):
        """
        处理整个BioC目录，生成训练集和推理数据集
        """
        print(f"开始处理BioC目录: {self.bioc_dir}")
        
        all_training_data = []
        inference_files = []
        
        # 遍历所有子目录
        for subdir in self.bioc_dir.iterdir():
            if not subdir.is_dir():
                continue
            
            self.stats['total_files'] += 1
            print(f"\n处理目录: {subdir.name}")
            
            # 查找lwit.xml文件（训练数据）
            lwit_file = subdir / "lwit.xml"
            if lwit_file.exists():
                training_data = self.parse_lwit_xml(lwit_file)
                all_training_data.extend(training_data)
                self.stats['training_samples'] += len(training_data)
            
            # 查找INITIAL_CAS.xml文件（推理数据）
            initial_cas_file = subdir / "INITIAL_CAS.xml"
            if initial_cas_file.exists():
                text_content = self.parse_initial_cas_xml(initial_cas_file)
                if text_content:
                    inference_files.append((subdir.name, text_content))
                    self.stats['inference_files'] += 1
        
        # 生成训练集文件
        self.generate_training_file(all_training_data)
        
        # 生成推理数据集文件
        self.generate_inference_files(inference_files)
        
        # 打印统计信息
        self.print_statistics()
    
    def generate_training_file(self, training_data: List[Tuple[str, str]]):
        """
        生成训练集文件
        
        Args:
            training_data: 训练数据列表
        """
        training_file = self.output_dir / "phenobert_training_data.txt"
        
        # 去重并排序
        unique_data = list(set(training_data))
        unique_data.sort(key=lambda x: x[1])  # 按HPO ID排序
        
        with open(training_file, 'w', encoding='utf-8') as f:
            for phrase, hpo_id in unique_data:
                f.write(f"{phrase}\t{hpo_id}\n")
        
        print(f"\n训练集文件已生成: {training_file}")
        print(f"包含 {len(unique_data)} 个唯一的训练样本")
    
    def generate_inference_files(self, inference_files: List[Tuple[str, str]]):
        """
        生成推理数据集文件
        
        Args:
            inference_files: 推理文件列表，每个元素为(filename, text_content)
        """
        inference_dir = self.output_dir / "inference_data"
        inference_dir.mkdir(exist_ok=True)
        
        for filename, text_content in inference_files:
            # 创建对应的文本文件
            text_file = inference_dir / f"{filename}.txt"
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(text_content)
        
        print(f"\n推理数据集已生成: {inference_dir}")
        print(f"包含 {len(inference_files)} 个推理文件")
    
    def print_statistics(self):
        """打印处理统计信息"""
        print("\n" + "="*50)
        print("处理统计信息:")
        print(f"总处理文件数: {self.stats['total_files']}")
        print(f"训练样本数: {self.stats['training_samples']}")
        print(f"推理文件数: {self.stats['inference_files']}")
        print(f"唯一HPO术语数: {len(self.stats['unique_hpo_terms'])}")
        print("="*50)
        
        # 保存HPO术语列表
        hpo_terms_file = self.output_dir / "unique_hpo_terms.txt"
        with open(hpo_terms_file, 'w', encoding='utf-8') as f:
            for hpo_id in sorted(self.stats['unique_hpo_terms']):
                f.write(f"{hpo_id}\n")
        
        print(f"唯一HPO术语列表已保存到: {hpo_terms_file}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='BioC到PhenoBERT数据转换器')
    parser.add_argument('--bioc_dir', type=str, required=True,
                       help='BioC数据目录路径')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='输出目录路径')
    
    args = parser.parse_args()
    
    # 检查输入目录是否存在
    if not os.path.exists(args.bioc_dir):
        print(f"错误: 输入目录不存在: {args.bioc_dir}")
        return
    
    # 创建转换器并处理数据
    converter = BioCConverter(args.bioc_dir, args.output_dir)
    converter.process_directory()
    
    print(f"\n转换完成！输出目录: {args.output_dir}")


if __name__ == "__main__":
    # 如果没有命令行参数，使用默认路径
    import sys
    if len(sys.argv) == 1:
        # 使用默认路径 - 修正Windows路径格式
        bioc_dir = r"D:\code\phenotypeCR_eval-main\Annotations_BioC"
        output_dir = r"D:\code\phenotypeCR_eval-main\phenobert_converted_data"
        
        print(f"使用默认路径:")
        print(f"BioC目录: {bioc_dir}")
        print(f"输出目录: {output_dir}")
        
        converter = BioCConverter(bioc_dir, output_dir)
        converter.process_directory()
    else:
        main() 