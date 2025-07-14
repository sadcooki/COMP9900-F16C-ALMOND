#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhenoBERT性能评测脚本
自动对比预测结果和标准答案，计算准确率、召回率、F1分数等指标
"""

import os
import glob
from pathlib import Path
import argparse

def load_annotations(file_path):
    """
    加载注释文件，返回注释列表（允许重复）
    格式：起始位置[TAB]结束位置[TAB]片段[TAB]HPO_ID
    """
    annotations = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and '\t' in line:
                    parts = line.split('\t')
                    if len(parts) >= 4:
                        # 提取起始位置、结束位置、表型术语、HPO_ID
                        start = int(parts[0])
                        end = int(parts[1])
                        phenotype = parts[2]
                        hpo_id = parts[3]
                        # 新增：统一HPO_ID格式为HP_000XXXX
                        if hpo_id:
                            # URL只保留最后一段
                            if hpo_id.startswith('http'):
                                hpo_id = hpo_id.rstrip('/').split('/')[-1]
                            # 冒号转下划线
                            if hpo_id.startswith('HP:'):
                                hpo_id = hpo_id.replace('HP:', 'HP_')
                        # 保存完整的注释信息
                        annotations.append({
                            'start': start,
                            'end': end,
                            'phenotype': phenotype,
                            'hpo_id': hpo_id
                        })
    except Exception as e:
        print(f"加载文件 {file_path} 时出错: {e}")
    return annotations

def calculate_metrics(gold_annotations, pred_annotations):
    """
    计算性能指标，只用表型术语判断正确性，不考虑HPO_ID
    """
    # 将注释转换为可比较的格式
    gold_set = set()
    pred_set = set()
    
    # 处理标准答案：只用hpo_id作为判断标准
    for ann in gold_annotations:
        key = ann['hpo_id']
        gold_set.add(key)
    
    # 处理预测结果：只用hpo_id作为判断标准
    for ann in pred_annotations:
        key = ann['hpo_id']
        pred_set.add(key)
    
    # 计算TP, FP, FN
    tp = len(gold_set & pred_set)  # 真阳性：表型术语匹配
    fp = len(pred_set - gold_set)  # 假阳性：预测有但标准答案没有
    fn = len(gold_set - pred_set)  # 假阴性：标准答案有但预测没有
    
    # 计算指标
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'gold_total': len(gold_annotations),  # 原始数量（包含重复）
        'pred_total': len(pred_annotations),  # 原始数量（包含重复）
        'gold_unique_terms': len(gold_set),   # 去重后的术语数量
        'pred_unique_terms': len(pred_set)    # 去重后的术语数量
    }

def evaluate_single_file(gold_file, pred_file):
    """
    评估单个文件的性能
    """
    gold_annotations = load_annotations(gold_file)
    pred_annotations = load_annotations(pred_file)
    
    metrics = calculate_metrics(gold_annotations, pred_annotations)
    
    return {
        'file': os.path.basename(gold_file),
        'gold_count': len(gold_annotations),
        'pred_count': len(pred_annotations),
        **metrics
    }

def batch_evaluate(gold_dir, pred_dir, output_file=None):
    """
    批量评估所有文件
    """
    print(f"开始批量评估...")
    print(f"标准答案目录: {gold_dir}")
    print(f"预测结果目录: {pred_dir}")
    
    # 获取所有标准答案文件
    gold_files = glob.glob(os.path.join(gold_dir, "*.txt"))
    
    if not gold_files:
        print(f"错误: 在 {gold_dir} 中未找到标准答案文件")
        return
    
    print(f"找到 {len(gold_files)} 个标准答案文件")
    
    results = []
    total_tp = total_fp = total_fn = 0
    
    for gold_file in gold_files:
        # 构造对应的预测文件路径
        filename = os.path.basename(gold_file)
        pred_file = os.path.join(pred_dir, f"prediction_{filename}")
        
        if os.path.exists(pred_file):
            result = evaluate_single_file(gold_file, pred_file)
            results.append(result)
            
            # 累加总数
            total_tp += result['tp']
            total_fp += result['fp']
            total_fn += result['fn']
            
            print(f"文件: {filename}")
            print(f"  标准答案: {result['gold_count']} 个注释 (包含 {result['gold_unique_terms']} 个唯一表型术语)")
            print(f"  预测结果: {result['pred_count']} 个注释 (包含 {result['pred_unique_terms']} 个唯一表型术语)")
            print(f"  准确率: {result['precision']:.3f}")
            print(f"  召回率: {result['recall']:.3f}")
            print(f"  F1分数: {result['f1']:.3f}")
            print()
        else:
            print(f"警告: 未找到对应的预测文件 {pred_file}")
    
    # 计算总体指标
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0.0
    
    # 输出总体结果
    print("=" * 60)
    print("总体性能指标:")
    print(f"总TP: {total_tp}")
    print(f"总FP: {total_fp}")
    print(f"总FN: {total_fn}")
    print(f"总体准确率: {overall_precision:.3f}")
    print(f"总体召回率: {overall_recall:.3f}")
    print(f"总体F1分数: {overall_f1:.3f}")
    print("=" * 60)
    
    # 保存详细结果
    if output_file:
        save_detailed_results(results, output_file, {
            'total_tp': total_tp,
            'total_fp': total_fp,
            'total_fn': total_fn,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1
        })
    
    return {
        'total_tp': total_tp,
        'total_fp': total_fp,
        'total_fn': total_fn,
        'overall_precision': overall_precision,
        'overall_recall': overall_recall,
        'overall_f1': overall_f1,
        'detailed_results': results
    }

def save_detailed_results(results, output_file, overall_metrics):
    """
    保存详细的评估结果
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("PhenoBERT 性能评测报告\n")
        f.write("=" * 50 + "\n\n")
        
        # 总体指标
        f.write("总体性能指标:\n")
        f.write(f"总TP: {overall_metrics['total_tp']}\n")
        f.write(f"总FP: {overall_metrics['total_fp']}\n")
        f.write(f"总FN: {overall_metrics['total_fn']}\n")
        f.write(f"总体准确率: {overall_metrics['overall_precision']:.3f}\n")
        f.write(f"总体召回率: {overall_metrics['overall_recall']:.3f}\n")
        f.write(f"总体F1分数: {overall_metrics['overall_f1']:.3f}\n\n")
        
        # 详细结果
        f.write("详细结果:\n")
        f.write("-" * 50 + "\n")
        for result in results:
            f.write(f"文件: {result['file']}\n")
            f.write(f"  标准答案数量: {result['gold_count']} 个注释 (包含 {result['gold_unique_terms']} 个唯一术语)\n")
            f.write(f"  预测结果数量: {result['pred_count']} 个注释 (包含 {result['pred_unique_terms']} 个唯一术语)\n")
            f.write(f"  TP: {result['tp']}, FP: {result['fp']}, FN: {result['fn']}\n")
            f.write(f"  准确率: {result['precision']:.3f}\n")
            f.write(f"  召回率: {result['recall']:.3f}\n")
            f.write(f"  F1分数: {result['f1']:.3f}\n\n")
    
    print(f"详细结果已保存到: {output_file}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='PhenoBERT性能评测')
    parser.add_argument('--gold_dir', default='../phenotypeCR_eval-main/phenobert_converted_data/gold_standard',
                       help='标准答案目录')
    parser.add_argument('--pred_dir', default='prediction_results',
                       help='预测结果目录')
    parser.add_argument('--output', default='evaluation_report_nen.txt',
                       help='输出报告文件')
    
    args = parser.parse_args()
    
    # 检查目录是否存在
    if not os.path.exists(args.gold_dir):
        print(f"错误: 标准答案目录不存在: {args.gold_dir}")
        return
    
    if not os.path.exists(args.pred_dir):
        print(f"错误: 预测结果目录不存在: {args.pred_dir}")
        return
    
    # 执行批量评估
    results = batch_evaluate(args.gold_dir, args.pred_dir, args.output)
    
    if results:
        print(f"\n评估完成！详细报告已保存到: {args.output}")

if __name__ == "__main__":
    main() 