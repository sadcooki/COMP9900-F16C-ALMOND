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
        
# Calculate the overfit signal
        acc_gap = train_accuracy - val_metrics['accuracy']
        self.overfitting_signals.append(acc_gap)
    
    def plot_curves(self, save_path=None):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
# Loss curve
        ax1.plot(self.epochs, self.train_losses, 'b-', label='Training Loss', linewidth=2, marker='o')
        ax1.plot(self.epochs, self.val_losses, 'r-', label='Validation Loss', linewidth=2, marker='s')
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
# Accuracy curve
        ax2.plot(self.epochs, self.train_accuracies, 'b-', label='Training Accuracy', linewidth=2, marker='o')
        ax2.plot(self.epochs, self.val_accuracies, 'g-', label='Validation Accuracy', linewidth=2, marker='s')
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
# Overfitting signals
        ax3.plot(self.epochs, self.overfitting_signals, 'orange', label='Accuracy Gap', linewidth=2, marker='d')
        ax3.axhline(y=0.05, color='r', linestyle='--', label='Overfitting Threshold (0.05)')
        ax3.set_title('Overfitting Signal (Train-Val Accuracy Gap)', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy Gap')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
# F1 score
        ax4.plot(self.epochs, self.val_f1s, 'purple', label='Validation F1', linewidth=2, marker='^')
        ax4.set_title('Validation F1 Score', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('F1 Score')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"The training curve has been saved to: {save_path}")
        
        plt.show()

class DataAugmentation:
    @staticmethod
    def word_dropout(words, dropout_prob=0.1):
        """Randomly discard some vocabulary, but make sure it is not empty"""
        if len(words) <= 2:  # Keep at least two words
            return words
        
        augmented_words = []
        for word in words:
            if random.random() > dropout_prob:
                augmented_words.append(word)
        
# Make sure there is at least one word
        if len(augmented_words) == 0:
            return [words[0]]  # Return to the first word
        elif len(augmented_words) < 2 and len(words) >= 2:
            return words[:2]  # Make sure to have at least two words
        
        return augmented_words

# Mixed precision loss function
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

# Data loading and preprocessing
data_set_loader = CSVLoader(
    headers=('raw_words', 't_target'), sep='\t'
)

embed = BertEmbedding(Vocabulary(), 
                     model_dir_or_name='F:/unsw/COMP9900/Phenobert-zy/capstone-project-25t2-9900-f16c-almond/phenoBert-zy/phenobert/embeddings/biobert_v1.1_pubmed',
                     include_cls_sep=True, pool_method="max")

def addWordPiece(instance):
    sentence = instance["p_words"]
    
# Verify input
    if not sentence or len(sentence) == 0:
        print(f"Warning: If empty sentences are found, use default tokens")
        return [[embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]]]
    
# Apply data enhancement (more conservative)
    if random.random() < 0.2:  # Reduce to 20% probability to apply word dropout
        sentence = DataAugmentation.word_dropout(sentence, dropout_prob=0.05)  # Lower dropout rate
    
    results = []
    for word in sentence:
        try:
# Make sure word is not empty
            if not word or len(word.strip()) == 0:
                word = '[UNK]'
            
            tokens = embed.model.tokenzier.wordpiece_tokenizer.tokenize(word)
            if not tokens:  # If the tokenization result is empty
                tokens = ['[UNK]']
            
            token_ids = embed.model.tokenzier.convert_tokens_to_ids(tokens)
            if not token_ids:  # If the conversion result is empty
                token_ids = [embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]]
                
            results.append(token_ids)
        except Exception as e:
            print(f"Warning: An error occurred while processing the word '{word}': {e}")
# Use UNK token as fallback
            results.append([embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]])
    
# Make sure results are not empty
    if not results:
        results = [[embed.model.tokenzier.convert_tokens_to_ids(['[UNK]'])[0]]]
    
    return results

def addWords(instance):
    sentence = instance["raw_words"].lower()
    
# Verify input
    if not sentence or "::" not in sentence:
        print(f"Warning: Invalid sentence format: '{sentence}'")
        return ["[UNK]", "[SEP]", "[UNK]"]
    
    try:
        inter = sentence.split("::")
        if len(inter) != 2:
            print(f"Warning: Sentence segmentation exception: {inter}")
            return ["[UNK]", "[SEP]", "[UNK]"]
            
        word1, word2 = inter[0].strip(), inter[1].strip()
        
# Handle punctuation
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
        
# Make sure the results are not empty and meaningful
        if not result or len(result) < 3:
            return ["[UNK]", "[SEP]", "[UNK]"]
            
        return result
        
    except Exception as e:
        print(f"Error: An error occurred while processing sentence '{sentence}': {e}")
        return ["[UNK]", "[SEP]", "[UNK]"]

def addSeqlen(instance):
    words = instance["p_words"]
    return max(len(words), 1)  # Ensure that the sequence length is at least 1

def processNum(instance):
    inter = instance["t_words"]
    if not inter:
        return [1]  # Default length
    results = [max(len(item), 1) for item in inter]  # Make sure each length is at least 1
    return results

def processItem(instance):
    inter = instance["t_words"]
    if not inter:
        return [0]  # Return to the default token id
    
    results = []
    for item in inter:
        if item:  # Make sure the item is not empty
            results.extend(item)
        else:
            results.append(0)  # Add default token
    
    return results if results else [0]

def processTarget(instance):
    target = instance["t_target"]
    try:
        return int(target)
    except (ValueError, TypeError):
        print(f"Warning: Invalid target value: {target}, use default value 0")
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
                print(f"An error occurred while evaluating the batch:{e}")
                continue
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    metrics = metric.get_metric()
    
    return avg_loss, metrics

def validate_dataset(dataset, name):
    """Verify the integrity of the dataset"""
    print(f"\nVerify {name} dataset...")
    
    invalid_count = 0
    for i, instance in enumerate(dataset):
        try:
# Check the keyword fields
            if not hasattr(instance, 'word_pieces') or not instance['word_pieces']:
                print(f"Warning: Instance {i} word_pieces are missing")
                invalid_count += 1
                continue
            
            if not hasattr(instance, 'word_nums') or not instance['word_nums']:
                print(f"Warning: Instance {i} word_nums is missing")
                invalid_count += 1
                continue
                
            if len(instance['word_pieces']) == 0:
                print(f"Warning: Instance {i} word_pieces is empty")
                invalid_count += 1
                continue
                
        except Exception as e:
            print(f"An error occurred while verifying instance {i}: {e}")
            invalid_count += 1
    
    print(f"{name} dataset verification is completed, {invalid_count} problem instances are found")
    return invalid_count == 0

def train():
    print("Start data preprocessing...")
    
# Radical anti-overfit parameter settings
    n_epochs = 15
    
    try:
        train_set = data_set_loader._load(r'F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\models\bert_train_ready_formatted.txt')
        print(f"Original dataset size: {len(train_set)}")
        
# Increase the validation set ratio to 25%
        train_set, tmp_set = train_set.split(0.25)
        val_set, test_set = tmp_set.split(0.5)
        data_bundle = [train_set, val_set, test_set]

        print("Start applying data processing pipeline...")
        for i, dataset in enumerate(data_bundle):
            dataset_name = ["Training Set", "Verification Set", "Test Set"][i]
            print(f"Processing {dataset_name}...")
            
            try:
                dataset.apply(addWords, new_field_name="p_words")
                dataset.apply(addWordPiece, new_field_name="t_words")
                dataset.apply(processItem, new_field_name="word_pieces")
                dataset.apply(processNum, new_field_name="word_nums")
                dataset.apply(addSeqlen, new_field_name="seq_len")
                dataset.apply(processTarget, new_field_name="target")
                
# Verify the processed data
                validate_dataset(dataset, dataset_name)
                
            except Exception as e:
                print(f"An error occurred while processing {dataset_name}: {e}")
                raise

        for dataset in data_bundle:
            dataset.field_arrays["word_pieces"].is_input = True
            dataset.field_arrays["seq_len"].is_input = True
            dataset.field_arrays["word_nums"].is_input = True
            dataset.field_arrays["target"].is_target = True

        print("Radical Anti-Overfit Mode -Dataset Information:")
        print("Trainset has " + str(len(train_set)) + " instances.")
        print("Validateset has " + str(len(val_set)) + " instances.")
        print("Testset has " + str(len(test_set)) + " instances.")
        
        from fastNLP.models.Mybert import BertForSentenceMatching
        from fastNLP import DataSetIter
        from fastNLP.core.utils import _pseudo_tqdm as tqdm
        
# Create a model
        print("Creating and initializing model...")
        model = BertForSentenceMatching(embed, 3)
        if torch.cuda.is_available():
            model = _move_model_to_device(model, device=0)
        
# Radical training parameters
        train_batch = DataSetIter(batch_size=4, dataset=train_set, sampler=None)
        
# More conservative optimizer settings
        optimizer = torch.optim.AdamW(model.parameters(), 
                                     lr=5e-6,           # Very low learning rate
                                     weight_decay=0.2,  # Strong weight decay
                                     eps=1e-8)
        
# More radical learning rate scheduling
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=3, T_mult=2, eta_min=1e-7
        )
        
# Use Focal Loss to handle category imbalance and reduce overfitting
        Lossfunc = FocalLoss(alpha=1, gamma=2)
        
# Strict early stop mechanism
        early_stopping = EarlyStopping(patience=3, min_delta=0.0001)
        history = TrainingHistory()
        
# Add overfit monitoring
        overfitting_patience = 2
        overfitting_counter = 0
        
        print("Start training...")
        with tqdm(total=n_epochs, postfix='loss:{0:<6.5f}', leave=False, dynamic_ncols=True) as pbar:
            print_every = 5
            for epoch in range(1, n_epochs + 1):
                pbar.set_description_str(desc="Epoch {}/{}".format(epoch, n_epochs))
                
# Training phase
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
                        
# Add noise to the output (more conservative)
                        if model.training and random.random() < 0.1:
                            noise = torch.randn_like(output['pred']) * 0.005
                            output['pred'] = output['pred'] + noise
                        
                        loss = Lossfunc(output['pred'], batch_y['target'])
                        
                        loss.backward()
                        
# Stricter gradient clipping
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
                        print(f"An error occurred while processing batch {step}: {e}")
                        continue
                
                if successful_batches == 0:
                    print(f"Error: Epoch {epoch} had no successful training batches")
                    break
                
# Verification phase
                avg_epoch_loss = epoch_loss / successful_batches
                train_metrics = train_metric.get_metric()
                
                try:
                    val_loss, val_metrics = evaluate_model_with_loss(model, val_set, Lossfunc)
                except Exception as e:
                    print(f"An error occurred while verifying: {e}")
                    continue
                
# Learning rate scheduling
                scheduler.step()
                
# Record training history
                history.add_epoch(epoch, avg_epoch_loss, val_loss, train_metrics['accuracy'], val_metrics)
                
# Overfit monitoring
                accuracy_gap = train_metrics['accuracy'] - val_metrics['accuracy']
                
                print(f"\nEpoch {epoch}/{n_epochs} Results:")
                print(f"Training Loss: {avg_epoch_loss:.6f} | Training Accuracy: {train_metrics['accuracy']:.4f}")
                print(f"Validation Loss: {val_loss:.6f} | Validation Accuracy: {val_metrics['accuracy']:.4f}")
                print(f"Accuracy Gap: {accuracy_gap:.4f}")
                print(f"Validation F1: {val_metrics['f1']:.4f}")
                print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")
                print(f"Successful Batches: {successful_batches}/{step}")
                
# Overfit warning
                if accuracy_gap > 0.02:
                    print(f"Overfitting warning: Accuracy gap {accuracy_gap:.4f} > 0.02")
                    overfitting_counter += 1
                    if overfitting_counter >= overfitting_patience:
                        print("Detected persistent overfitting, stopping training early")
                        break
                else:
                    overfitting_counter = 0
                
                print("-" * 70)
                
# Early stopping inspection
                early_stopping(val_metrics['f1'], model)
                if early_stopping.early_stop:
                    print(f"Early stopping activated, stopping training at epoch {epoch}")
                    break
                
# Save the best model
                if early_stopping.counter == 0:
                    try:
                        from fastNLP.io import ModelSaver
                        saver = ModelSaver(r"F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\models\bert_model_anti_overfit.pkl")
                        saver.save_pytorch(model, param_only=False)
                        print("Save the current best model")
                    except Exception as e:
                        print(f"An error occurred while saving the model: {e}")

            pbar.close()
        
# Testing phase
        print("\n" + "="*70)
        print("Final Test Results")
        print("="*70)
        
        try:
            test_loss, test_metrics = evaluate_model_with_loss(model, test_set, Lossfunc)
            
            print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"Test Precision: {test_metrics['precision']:.4f}")
            print(f"Test Recall: {test_metrics['recall']:.4f}")
            print(f"Test F1: {test_metrics['f1']:.4f}")
            
# Overfitting final diagnosis
            if len(history.train_accuracies) > 0 and len(history.val_accuracies) > 0:
                final_gap = history.train_accuracies[-1] - history.val_accuracies[-1]
                print(f"\nFinal training-verification accuracy gap: {final_gap:.4f}")
                if final_gap < 0.02:
                    print(" Good generalization ability of the model (gap < 0.02)")
                elif final_gap < 0.05:
                    print(" Slight overfitting (gap between 0.02-0.05)")
                else:
                    print(" Severe overfitting (gap > 0.05)")

# Draw detailed training curves
            try:
                curves_save_path = r"F:\unsw\COMP9900\Phenobert-zy\capstone-project-25t2-9900-f16c-almond\phenoBert-zy\phenobert\models\anti_overfitting_curves.png"
                history.plot_curves(save_path=curves_save_path)
            except Exception as e:
                print(f"Error occurred while plotting training curves: {e}")

            return history, test_metrics
            
        except Exception as e:
            print(f"Error occurred during testing phase: {e}")
            return history, {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0}
    
    except Exception as e:
        print(f"Error occurred during training phase: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    print("Start aggressive anti-overfit training mode (enhanced error handling version)")
    print("Main Improvement:")
    print("-Very low learning rate (5e-6)")
    print("-strong weight decay (0.2)")
    print("-Small batch size (4)")
    print("-Focal Loss")
    print("-Cosine annealing learning rate scheduling")
    print("-Strict early stop (patience=3)")
    print("-Real-time overfit monitoring")
    print("-Data Enhancement")
    print("-Enhanced error handling and data verification")
    print("-empty sequence protection mechanism")
    print("-" *50)
    
    try:
        history, test_metrics = train()
        print("\n Training completed!")
    except Exception as e:
        print(f"\n Error occurred during training: {e}")
        import traceback
        traceback.print_exc()