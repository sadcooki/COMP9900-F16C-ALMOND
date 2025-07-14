#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhenoBERT推理脚本 - 简化版
专门用于对推理数据进行表型注释预测
"""

import os
import sys
import glob
from pathlib import Path

# 添加phenobert路径到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
phenobert_utils_path = os.path.join(current_dir, 'phenobert', 'utils')
sys.path.insert(0, phenobert_utils_path)

def predict_single_text(text, output_file=None):
    """
    对单个文本进行预测
    
    Args:
        text: 输入文本
        output_file: 输出文件路径（可选）
    
    Returns:
        预测结果字符串
    """
    try:
        from api import annotate_text
        
        print(f"输入文本: {text[:100]}{'...' if len(text) > 100 else ''}")
        
        # 进行预测
        result = annotate_text(text)
        
        print(f"预测结果:")
        print(result)
        
        # 保存到文件（如果指定）
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"输入文本:\n{text}\n\n")
                f.write(f"预测结果:\n{result}\n")
            print(f"结果已保存到: {output_file}")
        
        return result
        
    except Exception as e:
        print(f"预测失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_from_inference_data(inference_data_dir, output_dir=None, max_files=None):
    """
    对推理数据目录中的文件进行预测
    
    Args:
        inference_data_dir: 推理数据目录路径
        output_dir: 输出目录路径（可选）
        max_files: 最大处理文件数量（可选，用于测试）
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有推理文件
    inference_files = glob.glob(os.path.join(inference_data_dir, "*.txt"))
    
    if max_files:
        inference_files = inference_files[:max_files]
    
    print(f"找到 {len(inference_files)} 个推理文件")
    
    results = []
    
    for i, file_path in enumerate(inference_files):
        print(f"\n{'='*60}")
        print(f"处理文件 {i+1}/{len(inference_files)}: {os.path.basename(file_path)}")
        print(f"{'='*60}")
        
        try:
            # 读取文本
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
            
            if not text:
                print("文件为空，跳过")
                continue
            
            # 进行预测
            result = predict_single_text(text)
            
            if result:
                results.append({
                    'file': os.path.basename(file_path),
                    'text': text[:200] + '...' if len(text) > 200 else text,
                    'result': result
                })
                
                # 保存单个文件结果
                if output_dir:
                    output_file = os.path.join(output_dir, f"prediction_{os.path.basename(file_path)}")
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(f"文件: {os.path.basename(file_path)}\n")
                        f.write(f"输入文本:\n{text}\n\n")
                        f.write(f"预测结果:\n{result}\n")
        
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
    
    return results

def create_prediction_report(results, output_file):
    """
    创建预测报告
    
    Args:
        results: 预测结果列表
        output_file: 输出文件路径
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PhenoBERT 推理预测报告\n")
        f.write("=" * 50 + "\n\n")
        
        for i, result in enumerate(results):
            f.write(f"样本 {i+1}:\n")
            f.write(f"文件: {result.get('file', 'N/A')}\n")
            f.write(f"输入: {result.get('text', 'N/A')}\n")
            if 'result' in result:
                f.write(f"预测结果:\n{result['result']}\n")
            else:
                f.write("预测结果: 预测失败\n")
            f.write("-" * 50 + "\n\n")
    
    print(f"预测报告已保存到: {output_file}")

def main():
    """主函数"""
    print("PhenoBERT 推理脚本")
    print("=" * 60)
    
    # 设置路径
    converted_data_dir = "../phenotypeCR_eval-main/phenobert_converted_data"
    inference_data_dir = os.path.join(converted_data_dir, "inference_data")
    output_dir = "prediction_results"
    
    # 检查路径是否存在
    if not os.path.exists(inference_data_dir):
        print(f"错误: 推理数据目录不存在: {inference_data_dir}")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 询问处理文件数量
    print("请选择处理模式:")
    print("1. 测试模式 (处理前5个文件)")
    print("2. 完整模式 (处理所有文件)")
    print("3. 自定义模式 (指定文件数量)")
    
    try:
        choice = input("请输入选择 (1/2/3): ").strip()
        
        if choice == "1":
            max_files = 5
            print("选择测试模式，处理前5个文件")
        elif choice == "2":
            max_files = None
            print("选择完整模式，处理所有文件")
        elif choice == "3":
            max_files = int(input("请输入要处理的文件数量: "))
            print(f"选择自定义模式，处理前{max_files}个文件")
        else:
            print("无效选择，使用测试模式")
            max_files = 5
    except:
        print("输入错误，使用测试模式")
        max_files = 5
    
    # 对推理数据进行预测
    print(f"\n开始对推理数据进行预测...")
    inference_results = predict_from_inference_data(inference_data_dir, output_dir, max_files)
    
    # 创建推理结果报告
    print(f"\n创建推理结果报告...")
    report_file = os.path.join(output_dir, "inference_prediction_report.txt")
    create_prediction_report(inference_results, report_file)
    
    # 示例：对自定义文本进行预测
    print(f"\n自定义文本预测示例...")
    custom_text = "The patient presents with short stature, hearing loss, and facial dysmorphism."
    custom_result = predict_single_text(
        custom_text, 
        os.path.join(output_dir, "custom_prediction.txt")
    )
    
    print(f"\n{'='*60}")
    print("推理预测完成！")
    print(f"结果保存在: {output_dir}")
    print(f"推理报告: {report_file}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 