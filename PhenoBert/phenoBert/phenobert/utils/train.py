import os
import json
import torch
import fasttext
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from torch.utils.data import DataLoader
from model import HPO_model_Layer1
from util import PhraseDataSet4trainCNN, ModelSaver, ModelLoader, HPOTree, fasttext_model_path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Hyperparameters and paths
# train_file_path="F:/unsw/COMP9900/PhenoBert-github/capstone-project-25t2-9900-f16c-almond/PhenoBERT/phenobert/models/train_my.txt"
# val_file_path="F:/unsw/COMP9900/PhenoBert-github/capstone-project-25t2-9900-f16c-almond/PhenoBERT/phenobert/models/val_my.txt"
# test_file_path="F:/unsw/COMP9900/PhenoBert-github/capstone-project-25t2-9900-f16c-almond/PhenoBERT/phenobert/models/test_my.txt"
# model_save_path="../models/HPOModel_H_my/model_layer1.pkl"
train_file_path = os.path.join(BASE_DIR, '..', 'models', 'train_my.txt')
val_file_path   = os.path.join(BASE_DIR, '..', 'models', 'val_my.txt')
test_file_path  = os.path.join(BASE_DIR, '..', 'models', 'test_my.txt')
model_save_path = os.path.join(BASE_DIR, '..', 'models', 'HPOModel_H_my', 'model_layer1.pkl')


device=torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
batch_size = 256
k_value = 5
threshold = 0.8
num_epoches = 100
print_every = 40
learning_rate = 2e-3

# Prepare Data
hpo_tree = HPOTree()
fasttext_model = fasttext.load_model(fasttext_model_path)
l1_num = hpo_tree.n_concept_l1
embedding_dim = fasttext_model.get_dimension()

trainset = PhraseDataSet4trainCNN(train_file_path, fasttext_model, hpo_tree, l1_num)
valset = PhraseDataSet4trainCNN(val_file_path, fasttext_model, hpo_tree, l1_num)
testset = PhraseDataSet4trainCNN(test_file_path, fasttext_model, hpo_tree, l1_num)

trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
valloader = DataLoader(valset, batch_size=batch_size)
testloader = DataLoader(testset, batch_size=batch_size)

# Model and optimizer
model = HPO_model_Layer1(in_channels=embedding_dim, out_channels=1024,
                         output_dim1=1024, output_dim2=1024, n_class=l1_num).to(device)
optimizer = torch.optim.Adam(params=model.parameters(), lr=learning_rate)
loss_func = nn.BCELoss()

# Storage
train_losses, val_losses, train_f1s, val_f1s = [], [], [], []

def evaluate(model, dataloader):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in dataloader:
            x = [batch["data"].float().to(device), batch["seq_len"].int().to(device)]
            y = batch["target"].to(device)
            output = model(x)
            total_loss += loss_func(output, y).item()
            pred_bin = (output > threshold).int().cpu().numpy()
            label_bin = y.int().cpu().numpy()
            all_preds.extend(pred_bin)
            all_labels.extend(label_bin)
    metrics = {
        "loss": total_loss / len(dataloader),
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, average="micro", zero_division=0),
        "recall": recall_score(all_labels, all_preds, average="micro", zero_division=0),
        "f1": f1_score(all_labels, all_preds, average="micro", zero_division=0)
    }
    return metrics

# Training loop
for epoch in range(num_epoches):
    model.train()
    total_loss = 0
    for step, batch in enumerate(trainloader):
        x = [batch["data"].float().to(device), batch["seq_len"].int().to(device)]
        y = batch["target"].to(device)
        output = model(x)
        loss = loss_func(output, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if (step + 1) % print_every == 0:
            print(f"[Epoch {epoch+1} Step {step+1}] Train Loss: {loss.item():.4f}")
    train_metrics = evaluate(model, trainloader)
    val_metrics = evaluate(model, valloader)
    train_losses.append(train_metrics["loss"])
    val_losses.append(val_metrics["loss"])
    train_f1s.append(train_metrics["f1"])
    val_f1s.append(val_metrics["f1"])
    print(f"Epoch {epoch+1} Summary:")
    print(f" Train => Loss: {train_metrics['loss']:.4f} | F1: {train_metrics['f1']:.4f} | Acc: {train_metrics['accuracy']:.4f}")
    print(f" Val   => Loss: {val_metrics['loss']:.4f} | F1: {val_metrics['f1']:.4f} | Acc: {val_metrics['accuracy']:.4f}")

# Save model
saver = ModelSaver(model_save_path)
saver.save(model)
print(f"Model saved to {model_save_path}")

# Plot curves
plt.figure(figsize=(10,5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.legend()
plt.title("Loss Curve")
plt.savefig("hpo_loss_curve.png")

plt.figure(figsize=(10,5))
plt.plot(train_f1s, label='Train F1')
plt.plot(val_f1s, label='Val F1')
plt.legend()
plt.title("F1 Score Curve")
plt.savefig("hpo_f1_curve.png")
print("Curves saved: hpo_loss_curve.png, hpo_f1_curve.png")

# Final evaluation
test_metrics = evaluate(model, testloader)
print("Test Performance:")
for k, v in test_metrics.items():
    print(f"{k}: {v:.4f}")