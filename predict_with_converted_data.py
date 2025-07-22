#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用转换后的数据进行PhenoBERT预测
展示如何使用phenobert_converted_data目录中的数据进行预测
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
        #from api import annotate_text
        import sys
        sys.path.insert(0, r"F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\utils")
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

def predict_from_inference_data(inference_data_dir, output_dir=None):
    """
    对推理数据目录中的所有文件进行预测
    
    Args:
        inference_data_dir: 推理数据目录路径
        output_dir: 输出目录路径（可选）
    """
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有推理文件
    inference_files = glob.glob(os.path.join(inference_data_dir, "*.txt"))
    
    print(f"找到 {len(inference_files)} 个推理文件")
    
    results = []
    for i, file_path in enumerate(inference_files[:5]):
    #for i, file_path in enumerate(inference_files):  # 处理所有文件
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

def batch_predict_from_training_data(training_data_file, num_samples=10):
    """
    从训练数据中提取短语进行批量预测（用于验证）
    
    Args:
        training_data_file: 训练数据文件路径
        num_samples: 预测样本数量
    """
    print(f"\n{'='*60}")
    print("从训练数据中提取短语进行批量预测验证")
    print(f"{'='*60}")
    
    try:
        with open(training_data_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        print(f"训练数据包含 {len(lines)} 个样本")
        
        # 随机选择一些样本进行预测
        import random
        selected_lines = random.sample(lines, min(num_samples, len(lines)))
        
        results = []
        
        for i, line in enumerate(selected_lines):
            line = line.strip()
            if '\t' in line:
                phrase, hpo_id = line.split('\t', 1)
                
                print(f"\n样本 {i+1}:")
                print(f"短语: {phrase}")
                print(f"真实HPO: {hpo_id}")
                
                # 进行预测
                result = predict_single_text(phrase)
                
                if result:
                    results.append({
                        'phrase': phrase,
                        'true_hpo': hpo_id,
                        'prediction': result
                    })
        
        return results
        
    except Exception as e:
        print(f"批量预测失败: {e}")
        import traceback
        traceback.print_exc()
        return []

def create_prediction_report(results, output_file):
    """
    创建预测报告
    
    Args:
        results: 预测结果列表
        output_file: 输出文件路径
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PhenoBERT 预测报告\n")
        f.write("=" * 50 + "\n\n")
        
        for i, result in enumerate(results):
            f.write(f"样本 {i+1}:\n")
            f.write(f"文件: {result.get('file', 'N/A')}\n")
            f.write(f"输入: {result.get('text', result.get('phrase', 'N/A'))}\n")
            if 'true_hpo' in result:
                f.write(f"真实HPO: {result['true_hpo']}\n")
            if 'result' in result:
                f.write(f"预测结果:\n{result['result']}\n")
            elif 'prediction' in result:
                f.write(f"预测结果:\n{result['prediction']}\n")
            else:
                f.write("预测结果: 预测失败\n")
            f.write("-" * 50 + "\n\n")
    
    print(f"预测报告已保存到: {output_file}")

def main():
    """主函数"""
    print("PhenoBERT 预测脚本")
    print("=" * 60)
    
    # 设置路径
    converted_data_dir = r"F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenotypeCR_eval-main\phenotypeCR_eval-main\phenobert_converted_data"
    inference_data_dir = os.path.join(converted_data_dir, "inference_data")
    training_data_file = os.path.join(converted_data_dir, "phenobert_training_data.txt")
    output_dir = "prediction_results"
    
    # 检查路径是否存在
    if not os.path.exists(inference_data_dir):
        print(f"错误: 推理数据目录不存在: {inference_data_dir}")
        return
    
    if not os.path.exists(training_data_file):
        print(f"错误: 训练数据文件不存在: {training_data_file}")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 对推理数据进行预测（主要任务）
    print("\n1. 对推理数据进行预测")
    inference_results = predict_from_inference_data(inference_data_dir, output_dir)
    
    # 2. 创建推理结果报告
    print("\n2. 创建推理结果报告")
    report_file = os.path.join(output_dir, "inference_prediction_report.txt")
    create_prediction_report(inference_results, report_file)
    
    # 3. 示例：对自定义文本进行预测
    print("\n3. 自定义文本预测示例")
    custom_text = "The patient presents with short stature, hearing loss, and facial dysmorphism."
    custom_result = predict_single_text(
        custom_text, 
        os.path.join(output_dir, "custom_prediction.txt")
    )
    
    # 4. 跳过验证模式（默认关闭）
    print("\n4. 验证模式已跳过（默认关闭）")
    print("如需验证模型性能，请使用 evaluate_performance.py 脚本")
    
    print(f"\n{'='*60}")
    print("预测完成！")
    print(f"结果保存在: {output_dir}")
    print(f"推理报告: {report_file}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 