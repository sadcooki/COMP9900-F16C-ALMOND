import os
import sys
import torch
import json
import glob
import gc
import ast
import logging
import argparse
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from OutputConverter import OutputConverter
import numpy as np

# Logging configuration
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

gc.collect()
torch.cuda.empty_cache()
device = "cuda" if torch.cuda.is_available() else "cpu"

def generate_prompt(data_point):
    instruction = (
        "You are a genetic counselor specializing in extracting demographic details "
        "and Human Phenotype Ontology (HPO) terms from text and generating a JSON object. "
        "Your task is to extract only the exact words or phrases present in the input text, "
        "without paraphrasing, inferring, or generating any information not explicitly stated. "
        "If demographic details or phenotype information are not explicitly mentioned, use 'unknown' as the value."
    )

    question = (
        "Read the following input text and generate a JSON-formatted output with the following keys: demographics and phenotypes. "
        "For the demographics key, create a sub-dictionary with age, sex, ethnicity, and race as keys. "
        "If both race and ethnicity are provided, keep them exactly as in the text without modification; "
        "if one is missing, do not attempt to infer it. "
        "For the phenotypes key, create a sub-dictionary where each HPO term exactly matches the wording in the text, "
        "and its corresponding HPO identifier is the value. "
        "Do not alter wording or add terms not explicitly mentioned. "
        "If any information is unavailable, return 'unknown' for that field.\n"
    )

    # Few-shot examples
    few_shots = """
Example 1:
Input: On examination of the extremities in the neonatal period, the patient was noted to have bowing of the right lower limb with an associated anterior skin dimple and leg length discrepancy.
Output: {
    "demographics": {
        "age": "unknown",
        "sex": "unknown",
        "ethnicity": "unknown",
        "race": "unknown"
    },
    "phenotypes": {
        "skin dimple": "HP:0010781",
        "leg length discrepancy": "HP:0100559",
        "lower limb bowing": "HP:0002979"
    }
}

Example 2:
Input: Strikingly, there were very short middle and distal phalanges with some traces of previous cone shaped epiphyses (fig 3C).
Output: {
    "demographics": {
        "age": "unknown",
        "sex": "unknown",
        "ethnicity": "unknown",
        "race": "unknown"
    },
    "phenotypes": {
        "distal phalanges short": "HP:0009882",
        "phalanges short": "HP:0005819",
        "phalanges cone shaped epiphyses": "HP:0034281"
    }
}
"""

    base_prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

    {system_prompt}<|eot_id|>
    
    <|start_header_id|>user<|end_header_id|>

    {user_prompt}{few_shots}Input: {data_input}<|eot_id|>
    
    <|start_header_id|>assistant<|end_header_id|>
    |==|Response|==|
    {{"""

    prompt = base_prompt.format(
        system_prompt=instruction,
        user_prompt=question,
        few_shots=few_shots,
        data_input=data_point.replace("'", "").replace('"', ''),
    )
    return prompt


def generate_output(model, data_point, tokenizer):
    prompt = generate_prompt(data_point)
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    
    with torch.no_grad():
        generation_output = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=11000,
            eos_token_id=terminators,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    response = generation_output[0][input_ids.shape[-1]:]
    output = tokenizer.decode(response, skip_special_tokens=True).strip()
    if len(input_ids[0]) > 11000:
        print("WARNING: Your text input has more than the predefined maximum 11000 tokens. The results may be defective.")
    return output

def read_text(input_file):
    if os.path.isfile(input_file):
        input_list = [input_file]
    else:
        input_list = glob.glob(input_file + "/*")
    input_dict = {}
    for f in input_list:
        file_name = os.path.basename(f).split('.')[0]
        with open(f, 'r') as r:
            data = r.readlines()
        data = [d.strip() for d in data]
        if isinstance(data, str):
            pass
        elif len(data) > 1:
            data = "\t".join(data)
        else:
            data = data[0]
        input_dict[file_name] = data
    return input_dict

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='PhenolLM Inference Script')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to the trained model directory (required)')
    parser.add_argument('--input_dir', type=str, default='testing/input/',
                       help='Input directory containing text files (default: testing/input/)')
    parser.add_argument('--output_dir', type=str, default='testing/output/',
                       help='Output directory for results (default: testing/output/)')
    
    args = parser.parse_args()
    
    # Configure paths
    input_dir = args.input_dir
    output_dir = args.output_dir
    model_path = args.model_path
    
    if not os.path.exists(model_path):
        logger.error(f"Model path does not exist: {model_path}")
        logger.error("Please ensure you provide the correct path to the trained model")
        return
    
    logger.info(f"Using trained model: {model_path}")
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")

    # 1. Load base model
    from modelscope import snapshot_download
    base_model_dir = snapshot_download(
        'LLM-Research/Meta-Llama-3-8B-Instruct',
        cache_dir='./models',
        ignore_file_pattern=['*.pth', '*.bin'],
        local_files_only=False
    )
    logger.info(f"Base model directory: {base_model_dir}")

    # 2. Load tokenizer from trained model (key modification!)
    logger.info(f"Loading tokenizer from trained model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    tokenizer.padding_side = "left"
    
    logger.info(f"Tokenizer vocabulary size: {len(tokenizer)}")

    # 3. Load base model and expand embeddings
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    # Adjust embedding layer to match trained tokenizer
    logger.info(f"Adjusting model embeddings to match tokenizer size: {len(tokenizer)}")
    base_model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    base_model.config.pad_token_id = tokenizer.pad_token_id

    # 4. Load trained LoRA weights (including trained embeddings)
    logger.info(f"Loading trained LoRA model: {model_path}")
    lora_model = PeftModel.from_pretrained(base_model, model_path)
    model = lora_model
    model.eval()

    print('Starting PhenoLLM inference')
    input_dict = read_text(input_dir)
    for file_name, text in tqdm(input_dict.items()):
        try:
            print(file_name)
            raw_output = ''
            attempt = 0
            while len(raw_output.strip()) == 0 and attempt < 3:
                raw_output = generate_output(model, text, tokenizer)
                attempt += 1

            os.makedirs(output_dir, exist_ok=True)
            output_name = os.path.join(output_dir, file_name + "_phenollm.txt")
            with open(output_name, 'w') as f:
                f.write("{" + raw_output)
            try:
                outputconverter = OutputConverter()
                raw_output = outputconverter.read_text(text=raw_output)
                processed_output = outputconverter.fix_dict()
                clean_output = ast.literal_eval(processed_output)
                with open(os.path.join(output_dir, file_name + "_phenollm.json"), 'w') as f:
                    json.dump(clean_output, f)
                print(clean_output)
            except:
                err = f"Please review the output file at {output_name}. The result was successfully generated; however, there may be some extra single or double quotes, or colons, which could cause a JSON format error. Please inspect and remove any of them."
                print(err)
                with open(os.path.join(output_dir, file_name + "_phenollm_jsonERROR.txt"), 'w') as f:
                    f.write(err)
                print(raw_output)
        except Exception as e:
            print(e)
            print("Cannot produce results for " + file_name)

if __name__ == "__main__":
    main()