import os
from datasets import load_dataset, Dataset
import datasets
import torch
from tokenizers import AddedToken, pre_tokenizers
from transformers import Trainer, TrainingArguments, AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
import numpy as np
from transformers import DataCollatorForSeq2Seq
torch.backends.cuda.matmul.allow_tf32 = True
import pandas as pd
from sklearn.model_selection import train_test_split
from datetime import datetime
from tqdm.auto import tqdm
import gc, json
from pathlib import Path
import logging

# Logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

gc.collect()
torch.cuda.empty_cache()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model download and loading
from modelscope import snapshot_download
model_dir = snapshot_download(
    'LLM-Research/Meta-Llama-3-8B-Instruct',
    cache_dir='./models',  # Specify cache directory
    ignore_file_pattern=['*.pth', '*.bin'],  # Ignore PyTorch format files
    local_files_only=False
)
tokenizer_name = model_dir
tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=False)

if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
tokenizer.padding_side = "left"

def form_json_output(data_point):
    phenotype_dict = {v:k for k,v in data_point['output'].items()}
    return {"demographics":{'age':data_point['age'], 'sex': data_point['sex'], 'ethnicity': data_point['ethnicity'], 'race':data_point['race']}, "phenotypes":phenotype_dict}

def tokenize(prompt, add_eos_token=True, tokenizer = tokenizer):
    CUTOFF_LEN = 11000 ## Maximum token length for a single input text (roughly 9000 words)
    result = tokenizer(
        prompt,
        truncation=True,
        max_length=CUTOFF_LEN,
        padding=False,
        return_tensors=None,
    )
    if (
        result["input_ids"][-1] != tokenizer.eos_token_id
        and len(result["input_ids"]) < CUTOFF_LEN
        and add_eos_token
    ):
        result["input_ids"].append(tokenizer.eos_token_id)
        result["attention_mask"].append(1)

    result["labels"] = result["input_ids"].copy()

    return result

def generate_prompt(data_point):
    json_output = form_json_output(data_point)
    instruction = "You are a genetic counselor specializing in extracting demographic details and Human Phenotype Ontology (HPO) terms from text and generating a JSON object. Your task is to provide accurate and concise information without generating random answers. When demographic details or phenotype information is not explicitly mentioned in the input, use 'unknown' as the value."
    question = "Read the following input text and generate a JSON-formatted output with the following keys: demographics and phenotypes.For the demographics key, create a sub-dictionary with age, sex, ethnicity, and race as keys, and where applicable, imply the race from ethnicity or ethnicity from race. For the phenotype key, create a sub-dictionary where each HPO term is a key, and its corresponding HPO identifier is the value. If any information is unavailable, return 'unknown' for that field.\nInput: "
    base_prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

    {system_prompt}<|eot_id|>
    
    <|start_header_id|>user<|end_header_id|>

    {user_prompt}<|eot_id|>
    
    <|start_header_id|>assistant<|end_header_id|>
    {model_answer}<|eot_id|><|end_of_text|>"""
    
    prompt = base_prompt.format(system_prompt = instruction,
                                user_prompt = question + data_point['input'],
                                model_answer = "\n|==|Response|==|\n" + str(json_output)
                                )
    return prompt

def generate_and_tokenize_prompt(data_point):
    full_prompt = generate_prompt(data_point)
    tokenized_full_prompt = tokenize(full_prompt)
    return tokenized_full_prompt

def defining_args():
    return """
    llama 3.1 8B (via modelscope) + LoRA (WITH EMBEDDING TRACKING)
    finetuning to extract demographics details and HPO information
    with instruction prompt
    instruction = "You are a genetic counselor specializing in extracting demographic details and Human Phenotype Ontology (HPO) terms from text and generating a JSON object. Your task is to provide accurate and concise information without generating random answers. When demographic details or phenotype information is not explicitly mentioned in the input, use 'unknown' as the value."
    question = "Read the following input text and generate a JSON-formatted output with the following keys: demographics and phenotypes.For the demographics key, create a sub-dictionary with age, sex, ethnicity, and race as keys, and where applicable, imply the race from ethnicity or ethnicity from race. For the phenotype key, create a sub-dictionary where each HPO term is a key, and its corresponding HPO identifier is the value. If any information is unavailable, return 'unknown' for that field.\nInput: "
    no RAG
    model_answer = "\n|==|Response|==|\n" + json_output
    {'demographics':{'age':,'sex':,'ethnicity':,'race':}, 'phenotypes':{}}
    synthetic data generated by Llama 3.1 70B + HPO DB (plus phenotagger labels)
    phenollm_mix_data.json
    LoRA Configuration (WITH EMBEDDING TRACKING):
    - r=16, lora_alpha=32, target_modules=["q_proj", "v_proj", "embed_tokens"]
    - lora_dropout=0.1, bias="none", task_type="CAUSAL_LM"
    - INCLUDES EMBEDDING LAYER TRAINING
    - TRACKS EMBEDDING CHANGES DURING TRAINING
    - SAVE STEPS: 50 (fine-grained tracking)
    - EPOCHS: 5
    - FINAL ANALYSIS ONLY (generate text report at training end)
    """

class EmbeddingTrackingTrainer(Trainer):
    """Custom Trainer class for tracking embedding changes"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.training_history = {
            'train_loss': [],
            'learning_rate': [],
            'epoch': [],
            'step': []
        }
        self.embedding_history = {
            'step': [],
            'hpo_embeddings': [],
            'embedding_stats': []
        }
        self.hpo_token_ids = None
        self.initial_embeddings = None
        
    def setup_embedding_tracking(self, model, tokenizer, hpo_ids):
        """Setup embedding tracking"""
        logger.info("Setting up embedding tracking...")
        
        # Get HPO token IDs
        self.hpo_token_ids = []
        for hpo_id in hpo_ids:
            token_id = tokenizer.convert_tokens_to_ids(hpo_id)
            if token_id != tokenizer.unk_token_id:
                self.hpo_token_ids.append(token_id)
        
        # Save initial embeddings
        embedding_layer = model.get_base_model().model.embed_tokens
        initial_embeddings = []
        for token_id in self.hpo_token_ids:
            embedding = embedding_layer.weight[token_id].detach().cpu().numpy()
            initial_embeddings.append(embedding)
        
        self.initial_embeddings = np.array(initial_embeddings)
        logger.info(f"Started tracking {len(self.hpo_token_ids)} HPO token embeddings")
    
    def capture_embeddings(self, model, step):
        """Capture current embeddings"""
        if self.hpo_token_ids is None:
            return
        
        embedding_layer = model.get_base_model().model.embed_tokens
        current_embeddings = []
        
        for token_id in self.hpo_token_ids:
            embedding = embedding_layer.weight[token_id].detach().cpu().numpy()
            current_embeddings.append(embedding)
        
        current_embeddings = np.array(current_embeddings)
        
        # Calculate changes
        embedding_changes = np.linalg.norm(current_embeddings - self.initial_embeddings, axis=1)
        
        # Save statistics
        stats = {
            'step': step,
            'mean_change': float(np.mean(embedding_changes)),
            'std_change': float(np.std(embedding_changes)),
            'max_change': float(np.max(embedding_changes)),
            'min_change': float(np.min(embedding_changes)),
            'total_tokens': len(embedding_changes)
        }
        
        self.embedding_history['step'].append(step)
        self.embedding_history['hpo_embeddings'].append(current_embeddings.tolist())
        self.embedding_history['embedding_stats'].append(stats)
        
        logger.info(f"Step {step}: Mean embedding change = {stats['mean_change']:.6f}")
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Record training logs"""
        super().on_log(args, state, control, logs, **kwargs)
        
        if logs is not None:
            if 'loss' in logs:
                self.training_history['train_loss'].append(logs['loss'])
                self.training_history['step'].append(state.global_step)
                self.training_history['epoch'].append(state.epoch)
                self.training_history['learning_rate'].append(logs.get('learning_rate', 0))
    
    def on_save(self, args, state, control, **kwargs):
        """Save model and embedding history"""
        super().on_save(args, state, control, **kwargs)
        
        # Capture current embeddings
        self.capture_embeddings(self.model, state.global_step)
        
        # Save embedding history
        embedding_file = os.path.join(args.output_dir, f'embedding_history_step_{state.global_step}.json')
        with open(embedding_file, 'w') as f:
            json.dump(self.embedding_history, f, indent=2)
    
    def save_final_analysis(self, output_dir):
        """Save final embedding analysis"""
        if len(self.embedding_history['step']) < 2:
            return
        
        # Save embedding statistics to text file
        stats_file = os.path.join(output_dir, 'final_embedding_stats.txt')
        with open(stats_file, 'w') as f:
            f.write("Final Embedding Analysis Summary\n")
            f.write("=" * 50 + "\n\n")
            
            steps = self.embedding_history['step']
            stats = self.embedding_history['embedding_stats']
            
            if len(stats) > 0:
                final_stats = stats[-1]
                f.write(f"Total Training Steps: {len(steps)}\n")
                f.write(f"Final Mean Change: {final_stats['mean_change']:.6f}\n")
                f.write(f"Final Max Change: {final_stats['max_change']:.6f}\n")
                f.write(f"Final Min Change: {final_stats['min_change']:.6f}\n")
                f.write(f"Total HPO Tokens: {final_stats['total_tokens']:,}\n")
                
                # Calculate change trend
                if len(stats) > 1:
                    first_mean = stats[0]['mean_change']
                    last_mean = stats[-1]['mean_change']
                    trend = "Decreasing" if last_mean < first_mean else "Increasing"
                    f.write(f"Embedding Change Trend: {trend}\n")
        
        logger.info(f"Final embedding statistics saved to: {stats_file}")

def main():
    """
    Set training parameters and train model with LoRA (WITH EMBEDDING TRACKING)
    """
    logger.info("Loading training data...")
    
    with open('phenollm_mix_data.json', 'r') as f:
        train_data = json.load(f)
    
    logger.info(f"Training data samples: {len(train_data)}")
    
    # Show example prompt
    logger.info("Example prompt:")
    print(generate_prompt(train_data[0]))
    
    # Process data
    logger.info("Processing training data...")
    train_data = list(map(generate_and_tokenize_prompt, tqdm(train_data, desc="Processing training data")))
    
    train_data = {key: [item[key] for item in train_data] for key in train_data[0]}
    train_data = Dataset.from_dict(train_data)
    
    # Load model
    logger.info("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        do_sample=True,
        torch_dtype=torch.bfloat16, 
        device_map='auto'
    )
    
    # Add HPO tokens
    logger.info("Adding HPO tokens...")
    with open('hpo_added_tokens_20250506.json', 'r') as f:
        name2hpo = json.load(f)
    all_hpo_ids = list(np.unique(list(name2hpo.values())))
    logger.info(f"Adding {len(all_hpo_ids)} HPO tokens")
    
    for hpo_id in tqdm(all_hpo_ids, desc='Adding Tokens'):
        tokenizer.add_tokens([AddedToken(hpo_id, single_word=True, normalized=False, special=False)], special_tokens=False)
    
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # Configure LoRA (including embedding layer)
    logger.info("Configuring LoRA (including embedding layer training)...")
    lora_config = LoraConfig(
        r=16,  # LoRA rank
        lora_alpha=32,  # LoRA alpha parameter
        target_modules=["q_proj", "v_proj", "embed_tokens"],  # Include embedding layer
        modules_to_save=['embed_tokens'],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    # Prepare model and apply LoRA
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters count
    model.print_trainable_parameters()
    
    # Create output directory
    c = datetime.now()
    out_dir = os.getcwd() + '/phenollm_lora' + str(c)
    os.makedirs(out_dir, exist_ok=True)
    out_dir_model = out_dir + '/model'
    os.makedirs(out_dir_model, exist_ok=True)
    
    # Save parameter configuration
    with open(out_dir + '/params.txt', 'w') as f:
        f.write(defining_args())
    
    logger.info(f"Output directory: {out_dir}")
    
    # Training arguments (including embedding tracking)
    training_args = TrainingArguments(
        output_dir=out_dir,
        warmup_ratio=0.3,
        optim="adamw_torch_fused",
        per_device_train_batch_size=4,  # Reduce batch size
        gradient_accumulation_steps=16,  # Increase gradient accumulation to maintain effective batch size
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_strategy="steps",
        logging_steps=50,
        save_strategy="steps",
        save_steps=50,  # Save every 50 steps for fine-grained tracking
        save_total_limit=1,
        bf16=True,
        tf32=True,
        do_eval=False,  # Disable validation
        weight_decay=0.01,
        push_to_hub=False,
        num_train_epochs=5,  
        report_to=None,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        logging_first_step=True,
        logging_dir=os.path.join(out_dir, 'logs'),
        # LoRA specific settings
        learning_rate=2e-4,  # LoRA typically uses higher learning rate
    )
    
    # Create custom trainer (including embedding tracking)
    trainer = EmbeddingTrackingTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)
    )
    
    # Setup embedding tracking
    trainer.setup_embedding_tracking(model, tokenizer, all_hpo_ids)
    
    logger.info("Starting training...")
    trainer.train()
    
    # Save final model
    logger.info("Saving final model...")
    trainer.save_model(out_dir_model)
    
    # Capture final embedding state
    trainer.capture_embeddings(trainer.model, trainer.state.global_step)
    
    # Save complete embedding history
    final_history_file = os.path.join(out_dir, 'complete_embedding_history.json')
    with open(final_history_file, 'w') as f:
        json.dump(trainer.embedding_history, f, indent=2)
    
    # Generate final embedding analysis report
    logger.info("Generating final embedding analysis report...")
    trainer.save_final_analysis(out_dir)
    
    logger.info("Training completed!")
    logger.info(f"Embedding change history saved to: {final_history_file}")
    logger.info(f"Final embedding statistics saved to: {out_dir}/final_embedding_stats.txt")

if __name__ == "__main__":
    main() 