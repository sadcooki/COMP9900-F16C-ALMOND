import torch
import torch.nn as nn
from fastNLP.io.loader import CSVLoader
from fastNLP import Vocabulary
from string import punctuation
from fastNLP.core.utils import _move_model_to_device
from fastNLP.core.utils import _move_dict_value_to_device
from fastNLP.core.utils import _get_model_device
from fastNLP.core.metrics import MetricBase
from fastNLP.embeddings.My_bert_embedding import BertEmbedding
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import torch.nn.functional as F
import random

class EnhancedMetric(MetricBase):
    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.predictions = []
        self.targets = []
        
    def evaluate(self, pred, target):
        if pred.dim() > 1:
            pred = torch.argmax(pred, dim=1)
        
        self.predictions.extend(pred.cpu().numpy().tolist())
        self.targets.extend(target.cpu().numpy().tolist())

    def get_metric(self, reset=True):
        if len(self.predictions) == 0:
            return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        
        accuracy = accuracy_score(self.targets, self.predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.targets, self.predictions, average='weighted', zero_division=0
        )
        
        if reset:
            self.reset()
            
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        self.early_stop = False
        
    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(model)
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
        else:
            self.best_score = val_score
            self.save_checkpoint(model)
            self.counter = 0
            
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()

class TrainingHistory:
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.val_precisions = []
        self.val_recalls = []
        self.val_f1s = []
        self.epochs = []
        self.overfitting_signals = []
        
    def add_epoch(self, epoch, train_loss, val_loss, train_accuracy, val_metrics):
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accuracies.append(train_accuracy)
        self.val_accuracies.append(val_metrics['accuracy'])
        self.val_precisions.append(val_metrics['precision'])
        self.val_recalls.append(val_metrics['recall'])
        self.val_f1s.append(val_metrics['f1'])
        
        # 计算过拟合信号
        acc_gap = train_accuracy - val_metrics['accuracy']
        self.overfitting_signals.append(acc_gap)
    
    def plot_curves(self, save_path=None):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 损失曲线
        ax1.plot(self.epochs, self.train_losses, 'b-', label='Training Loss', linewidth=2, marker='o')
        ax1.plot(self.epochs, self.val_losses, 'r-', label='Validation Loss', linewidth=2, marker='s')
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(self.epochs, self.train_accuracies, 'b-', label='Training Accuracy', linewidth=2, marker='o')
        ax2.plot(self.epochs, self.val_accuracies, 'g-', label='Validation Accuracy', linewidth=2, marker='s')
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 过拟合信号
        ax3.plot(self.epochs, self.overfitting_signals, 'orange', label='Accuracy Gap', linewidth=2, marker='d')
        ax3.axhline(y=0.05, color='r', linestyle='--', label='Overfitting Threshold (0.05)')
        ax3.set_title('Overfitting Signal (Train-Val Accuracy Gap)', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy Gap')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # F1分数
        ax4.plot(self.epochs, self.val_f1s, 'purple', label='Validation F1', linewidth=2, marker='^')
        ax4.set_title('Validation F1 Score', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('F1 Score')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练曲线已保存到: {save_path}")
        
        plt.show()

class DataAugmentation:
    @staticmethod
    def word_dropout(words, dropout_prob=0.1):
        """随机丢弃一些词汇，但确保不为空"""
        if len(words) <= 2:  # 保留至少两个词
            return words
        
        augmented_words = []
        for word in words:
            if random.random() > dropout_prob:
                augmented_words.append(word)
        
        # 确保至少有一个词
        if len(augmented_words) == 0:
            return [words[0]]  # 返回第一个词
        elif len(augmented_words) < 2 and len(words) >= 2:
            return words[:2]  # 确保至少两个词
        
        return augmented_words

# 混合精度损失函数
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# 数据加载和预处理
data_set_loader = CSVLoader(
    headers=('raw_words', 't_target'), sep='\t'
)

embed = BertEmbedding(Vocabulary(), 
                     model_dir_or_name='F:/unsw/COMP9900/Phenobert-zy/capstone-project-25t2-9900-f16c-almond/phenoBert-zy/phenobert/embeddings/biobert_v1.1_pubmed',
                     include_cls_sep=True, pool_method="max")

def addWordPiece(instance):
    sentence = instance["p_words"]
    
    # 验证输入
    if not sentence or len(sentence) == 0:
        print(f"警告: 发现空句子，使用默认tokens")
        return [[embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]]]
    
    # 应用数据增强（更保守）
    if random.random() < 0.2:  # 降低到20%概率应用word dropout
        sentence = DataAugmentation.word_dropout(sentence, dropout_prob=0.05)  # 更低的dropout率
    
    results = []
    for word in sentence:
        try:
            # 确保word不为空
            if not word or len(word.strip()) == 0:
                word = '[UNK]'
            
            tokens = embed.model.tokenzier.wordpiece_tokenizer.tokenize(word)
            if not tokens:  # 如果tokenization结果为空
                tokens = ['[UNK]']
            
            token_ids = embed.model.tokenzier.convert_tokens_to_ids(tokens)
            if not token_ids:  # 如果转换结果为空
                token_ids = [embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]]
                
            results.append(token_ids)
        except Exception as e:
            print(f"警告: 处理词汇 '{word}' 时出错: {e}")
            # 使用UNK token作为fallback
            results.append([embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]])
    
    # 确保results不为空
    if not results:
        results = [[embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]]]
    
    return results

def addWords(instance):
    sentence = instance["raw_words"].lower()
    
    # 验证输入
    if not sentence or "::" not in sentence:
        print(f"警告: 无效的句子格式: '{sentence}'")
        return ["[UNK]", "[SEP]", "[UNK]"]
    
    try:
        inter = sentence.split("::")
        if len(inter) != 2:
            print(f"警告: 句子分割异常: {inter}")
            return ["[UNK]", "[SEP]", "[UNK]"]
            
        word1, word2 = inter[0].strip(), inter[1].strip()
        
        # 处理标点符号
        def clean_word(word):
            if not word:
                return "[UNK]"
            cleaned = ""
            for c in word:
                if c in punctuation:
                    cleaned += " "
                else:
                    cleaned += c
            return cleaned.strip() if cleaned.strip() else "[UNK]"
        
        p_word1 = clean_word(word1)
        p_word2 = clean_word(word2)
        
        words = f"{p_word1} [SEP] {p_word2}"
        result = words.split()
        
        # 确保结果不为空且有意义
        if not result or len(result) < 3:
            return ["[UNK]", "[SEP]", "[UNK]"]
            
        return result
        
    except Exception as e:
        print(f"错误: 处理句子 '{sentence}' 时出错: {e}")
        return ["[UNK]", "[SEP]", "[UNK]"]

def addSeqlen(instance):
    words = instance["p_words"]
    return max(len(words), 1)  # 确保序列长度至少为1

def processNum(instance):
    inter = instance["t_words"]
    if not inter:
        return [1]  # 默认长度
    results = [max(len(item), 1) for item in inter]  # 确保每个长度至少为1
    return results

def processItem(instance):
    inter = instance["t_words"]
    if not inter:
        return [0]  # 返回默认token id
    
    results = []
    for item in inter:
        if item:  # 确保item不为空
            results.extend(item)
        else:
            results.append(0)  # 添加默认token
    
    return results if results else [0]

def processTarget(instance):
    target = instance["t_target"]
    try:
        return int(target)
    except (ValueError, TypeError):
        print(f"警告: 无效的目标值: {target}，使用默认值0")
        return 0

def evaluate_model_with_loss(model, dataset, loss_func, batch_size=4):
    from fastNLP import DataSetIter
    metric = EnhancedMetric()
    test_batch = DataSetIter(batch_size=batch_size, dataset=dataset, sampler=None)
    
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch_x, batch_y in test_batch:
            try:
                _move_dict_value_to_device(batch_x, batch_y, device=_get_model_device(model))
                output = model.forward(batch_x["word_pieces"], batch_x["word_nums"], batch_x["seq_len"])
                
                loss = loss_func(output['pred'], batch_y['target'])
                total_loss += loss.item()
                num_batches += 1
                
                pred_output = model.predict(batch_x["word_pieces"], batch_x["word_nums"], batch_x["seq_len"])
                metric(pred_output, batch_y)
            except Exception as e:
                print(f"评估批次时出错: {e}")
                continue
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    metrics = metric.get_metric()
    
    return avg_loss, metrics

def validate_dataset(dataset, name):
    """验证数据集的完整性"""
    print(f"\n验证 {name} 数据集...")
    
    invalid_count = 0
    for i, instance in enumerate(dataset):
        try:
            # 检查关键字段
            if not hasattr(instance, 'word_pieces') or not instance['word_pieces']:
                print(f"警告: 实例 {i} 缺少 word_pieces")
                invalid_count += 1
                continue
            
            if not hasattr(instance, 'word_nums') or not instance['word_nums']:
                print(f"警告: 实例 {i} 缺少 word_nums")
                invalid_count += 1
                continue
                
            if len(instance['word_pieces']) == 0:
                print(f"警告: 实例 {i} word_pieces 为空")
                invalid_count += 1
                continue
                
        except Exception as e:
            print(f"验证实例 {i} 时出错: {e}")
            invalid_count += 1
    
    print(f"{name} 数据集验证完成，发现 {invalid_count} 个问题实例")
    return invalid_count == 0

def train():
    print("🔧 开始数据预处理...")
    
    # 激进的防过拟合参数设置
    n_epochs = 15
    
    try:
        train_set = data_set_loader._load(r'F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\models\bert_train_ready_formatted.txt')
        print(f"原始数据集大小: {len(train_set)}")
        
        # 增加验证集比例到25%
        train_set, tmp_set = train_set.split(0.25)
        val_set, test_set = tmp_set.split(0.5)
        data_bundle = [train_set, val_set, test_set]

        print("🔄 应用数据处理管道...")
        for i, dataset in enumerate(data_bundle):
            dataset_name = ["训练集", "验证集", "测试集"][i]
            print(f"处理 {dataset_name}...")
            
            try:
                dataset.apply(addWords, new_field_name="p_words")
                dataset.apply(addWordPiece, new_field_name="t_words")
                dataset.apply(processItem, new_field_name="word_pieces")
                dataset.apply(processNum, new_field_name="word_nums")
                dataset.apply(addSeqlen, new_field_name="seq_len")
                dataset.apply(processTarget, new_field_name="target")
                
                # 验证处理后的数据
                validate_dataset(dataset, dataset_name)
                
            except Exception as e:
                print(f"处理 {dataset_name} 时出错: {e}")
                raise

        for dataset in data_bundle:
            dataset.field_arrays["word_pieces"].is_input = True
            dataset.field_arrays["seq_len"].is_input = True
            dataset.field_arrays["word_nums"].is_input = True
            dataset.field_arrays["target"].is_target = True

        print("激进防过拟合模式 - 数据集信息:")
        print("Trainset has " + str(len(train_set)) + " instances.")
        print("Validateset has " + str(len(val_set)) + " instances.")
        print("Testset has " + str(len(test_set)) + " instances.")
        
        from fastNLP.models.Mybert import BertForSentenceMatching
        from fastNLP import DataSetIter
        from fastNLP.core.utils import _pseudo_tqdm as tqdm
        
        # 创建模型
        print("🏗️ 创建和初始化模型...")
        model = BertForSentenceMatching(embed, 3)
        if torch.cuda.is_available():
            model = _move_model_to_device(model, device=0)
        
        # 激进的训练参数
        train_batch = DataSetIter(batch_size=4, dataset=train_set, sampler=None)
        
        # 更保守的优化器设置
        optimizer = torch.optim.AdamW(model.parameters(), 
                                     lr=5e-6,           # 极低的学习率
                                     weight_decay=0.2,  # 很强的权重衰减
                                     eps=1e-8)
        
        # 更激进的学习率调度
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=3, T_mult=2, eta_min=1e-7
        )
        
        # 使用Focal Loss处理类别不平衡并减少过拟合
        Lossfunc = FocalLoss(alpha=1, gamma=2)
        
        # 严格的早停机制
        early_stopping = EarlyStopping(patience=3, min_delta=0.0001)
        history = TrainingHistory()
        
        # 添加过拟合监控
        overfitting_patience = 2
        overfitting_counter = 0
        
        print("🚀 开始训练...")
        with tqdm(total=n_epochs, postfix='loss:{0:<6.5f}', leave=False, dynamic_ncols=True) as pbar:
            print_every = 5
            for epoch in range(1, n_epochs + 1):
                pbar.set_description_str(desc="Epoch {}/{}".format(epoch, n_epochs))
                
                # 训练阶段
                model.train()
                epoch_loss = 0
                train_metric = EnhancedMetric()
                step = 0
                successful_batches = 0
                
                for batch_x, batch_y in train_batch:
                    try:
                        step += 1
                        _move_dict_value_to_device(batch_x, batch_y, device=_get_model_device(model))
                        optimizer.zero_grad()
                        
                        output = model.forward(batch_x["word_pieces"], batch_x["word_nums"], batch_x["seq_len"])
                        
                        # 添加噪声到输出（更保守）
                        if model.training and random.random() < 0.1:
                            noise = torch.randn_like(output['pred']) * 0.005
                            output['pred'] = output['pred'] + noise
                        
                        loss = Lossfunc(output['pred'], batch_y['target'])
                        
                        loss.backward()
                        
                        # 更严格的梯度裁剪
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                        
                        optimizer.step()
                        epoch_loss += loss.item()
                        successful_batches += 1
                        
                        train_metric(output, batch_y)
                        
                        if step % print_every == 0:
                            avg_loss = epoch_loss / successful_batches if successful_batches > 0 else 0
                            print_output = "[epoch: {:>3} step: {:>4}] train loss: {:>4.6}".format(
                                epoch, step, avg_loss)
                            pbar.update(print_every)
                            pbar.set_postfix_str(print_output)
                            
                    except Exception as e:
                        print(f"训练批次 {step} 时出错: {e}")
                        continue
                
                if successful_batches == 0:
                    print(f"错误: Epoch {epoch} 没有成功的训练批次")
                    break
                
                # 验证阶段
                avg_epoch_loss = epoch_loss / successful_batches
                train_metrics = train_metric.get_metric()
                
                try:
                    val_loss, val_metrics = evaluate_model_with_loss(model, val_set, Lossfunc)
                except Exception as e:
                    print(f"验证时出错: {e}")
                    continue
                
                # 学习率调度
                scheduler.step()
                
                # 记录训练历史
                history.add_epoch(epoch, avg_epoch_loss, val_loss, train_metrics['accuracy'], val_metrics)
                
                # 过拟合监控
                accuracy_gap = train_metrics['accuracy'] - val_metrics['accuracy']
                
                print(f"\nEpoch {epoch}/{n_epochs} Results:")
                print(f"Training Loss: {avg_epoch_loss:.6f} | Training Accuracy: {train_metrics['accuracy']:.4f}")
                print(f"Validation Loss: {val_loss:.6f} | Validation Accuracy: {val_metrics['accuracy']:.4f}")
                print(f"Accuracy Gap: {accuracy_gap:.4f}")
                print(f"Validation F1: {val_metrics['f1']:.4f}")
                print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")
                print(f"Successful Batches: {successful_batches}/{step}")
                
                # 过拟合警告
                if accuracy_gap > 0.02:
                    print(f"⚠️  过拟合警告: 准确率差距 {accuracy_gap:.4f} > 0.02")
                    overfitting_counter += 1
                    if overfitting_counter >= overfitting_patience:
                        print("检测到持续过拟合，提前停止训练")
                        break
                else:
                    overfitting_counter = 0
                
                print("-" * 70)
                
                # 早停检查
                early_stopping(val_metrics['f1'], model)
                if early_stopping.early_stop:
                    print(f"早停机制激活，在第 {epoch} epoch停止训练")
                    break
                
                # 保存最佳模型
                if early_stopping.counter == 0:
                    try:
                        from fastNLP.io import ModelSaver
                        saver = ModelSaver(r"F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\models\bert_model_anti_overfit.pkl")
                        saver.save_pytorch(model, param_only=False)
                        print("✅ 保存当前最佳模型")
                    except Exception as e:
                        print(f"保存模型时出错: {e}")
                
            pbar.close()
        
        # 测试阶段
        print("\n" + "="*70)
        print("最终测试结果")
        print("="*70)
        
        try:
            test_loss, test_metrics = evaluate_model_with_loss(model, test_set, Lossfunc)
            
            print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"Test Precision: {test_metrics['precision']:.4f}")
            print(f"Test Recall: {test_metrics['recall']:.4f}")
            print(f"Test F1: {test_metrics['f1']:.4f}")
            
            # 过拟合最终诊断
            if len(history.train_accuracies) > 0 and len(history.val_accuracies) > 0:
                final_gap = history.train_accuracies[-1] - history.val_accuracies[-1]
                print(f"\n最终训练-验证准确率差距: {final_gap:.4f}")
                if final_gap < 0.02:
                    print("✅ 模型泛化能力良好 (差距 < 0.02)")
                elif final_gap < 0.05:
                    print("⚠️  轻微过拟合 (差距在 0.02-0.05 之间)")
                else:
                    print("❌ 严重过拟合 (差距 > 0.05)")
            
            # 绘制详细的训练曲线
            try:
                curves_save_path = r"F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\models\anti_overfitting_curves.png"
                history.plot_curves(save_path=curves_save_path)
            except Exception as e:
                print(f"绘制训练曲线时出错: {e}")
            
            return history, test_metrics
            
        except Exception as e:
            print(f"测试阶段出错: {e}")
            return history, {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0}
    
    except Exception as e:
        print(f"训练过程中出现严重错误: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    print("🚀 启动激进防过拟合训练模式 (增强错误处理版本)")
    print("主要改进:")
    print("- 极低学习率 (5e-6)")
    print("- 强权重衰减 (0.2)")
    print("- 小批次大小 (4)")
    print("- Focal Loss")
    print("- 余弦退火学习率调度")
    print("- 严格早停 (patience=3)")
    print("- 实时过拟合监控")
    print("- 数据增强")
    print("- 🆕 增强错误处理和数据验证")
    print("- 🆕 空序列保护机制")
    print("-" * 50)
    
    try:
        history, test_metrics = train()
        print("\n🎉 训练完成！")
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()