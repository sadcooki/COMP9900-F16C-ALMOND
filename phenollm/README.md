# PhenolLM: Phenotype Extraction with Large Language Models

PhenolLM is a fine-tuned large language model specifically designed for extracting demographic details and Human Phenotype Ontology (HPO) terms from medical text. The model is based on Llama 3.1 8B and fine-tuned using LoRA (Low-Rank Adaptation).

## Features

- **HPO Term Extraction**: Automatically identifies and extracts Human Phenotype Ontology terms from medical text
- **Demographic Information Extraction**: Extracts age, sex, ethnicity, and race information
- **LoRA Fine-tuning**: Efficient fine-tuning with Low-Rank Adaptation
- **Embedding Tracking**: Monitors embedding changes during training for better model understanding
- **JSON Output**: Structured output format for easy integration with downstream applications
- **Few-shot Learning**: Includes examples for improved extraction accuracy

## Requirements

- Python 3.10+
- CUDA-compatible GPU (48GB at least for training)
- 32GB+ RAM
- 50GB+ disk space for models and data

## Installation

### 1. Create a virtual environment
```bash
python -m venv phenollm_env
# On Windows
phenollm_env\Scripts\activate
# On Linux/Mac
source phenollm_env/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```
Note: The environment is automatically configured in the cloud and optimized for AI training, so the completeness of the `requirements.txt` has not been fully verified. Please install or update dependencies as needed.


### 3. Required data files
The following files are required for training and inference:
- `phenollm_mix_data.json` - Training dataset (44MB)
- `hpo_added_tokens_20250506.json` - HPO token mappings (1.8MB)

These files should be placed in the project root directory.


## Usage

### Training

To train the model with LoRA fine-tuning:

```bash
python phenollm_training_lora.py
```

**Training Configuration:**
- **Base Model**: Llama 3.1 8B Instruct
- **LoRA Rank**: 16
- **LoRA Alpha**: 32
- **Target Modules**: q_proj, v_proj, embed_tokens
- **Learning Rate**: 2e-4
- **Batch Size**: 4 (with gradient accumulation steps: 16)
- **Epochs**: 5
- **Save Steps**: 50

**Training Outputs:**
- Trained model weights in `phenollm_lora{timestamp}/model/`
- Embedding history in JSON format
- Final embedding statistics in `final_embedding_stats.txt`
- Training logs and parameters

### Inference

To run inference on new text:

```bash
python inference.py --model_path /path/to/trained/model
```

**Required Parameters:**
- `--model_path`: Path to the trained model directory (required)

**Optional Parameters:**
- `--input_dir`: Input directory containing text files (default: testing/input/)
- `--output_dir`: Output directory for results (default: testing/output/)

**Examples:**
```bash
# Basic usage with required model path
python inference.py --model_path phenollm_lora20251201_143022/model

# Custom input and output directories
python inference.py --model_path phenollm_lora20251201_143022/model --input_dir my_input/ --output_dir my_output/

# Help information
python inference.py --help
```

**Input Format:**
Place your input text files in the input directory (default: `testing/input/`). The script will process all `.txt` files in this directory.

**Output Format:**
- **Text Output**: `{filename}_phenollm.txt` - Raw model output
- **JSON Output**: `{filename}_phenollm.json` - Processed, structured output

**Example Input:**
```
On examination of the extremities in the neonatal period, the patient was noted to have bowing of the right lower limb with an associated anterior skin dimple and leg length discrepancy.
```

**Example Output:**
```json
{
    "demographics": {
        "age": "unknown",
        "sex": "unknown",
        "ethnicity": "unknown",
        "race": "unknown"
    },
    "phenotypes": {
        "skin dimple": "HP:0010781",
        "leg length discrepancy": "HP:0100559"
    }
}
```

## Configuration

### Model Configuration
The model uses the following configuration:
- **Architecture**: Llama 3.1 8B Instruct
- **Tokenizer**: Custom tokenizer with HPO terms
- **Training Method**: LoRA with embedding layer training
- **Precision**: bfloat16

### LoRA Configuration
```python
lora_config = LoraConfig(
    r=16,                    # LoRA rank
    lora_alpha=32,          # LoRA alpha parameter
    target_modules=["q_proj", "v_proj", "embed_tokens"],
    modules_to_save=['embed_tokens'],
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
```

## Training Monitoring

The training process includes comprehensive monitoring:

- **Embedding Tracking**: Monitors changes in HPO token embeddings during training
- **Training Loss**: Logged every 50 steps
- **Model Checkpoints**: Saved every 50 steps
- **Embedding Statistics**: Mean, max, min changes tracked and logged

## Testing

The project includes a testing framework:

1. **Input**: Place test text files in `testing/input/`
2. **Run**: Execute `python inference.py`
3. **Output**: Check results in `testing/output/`



### Model Download Issues
Set environment variable:
```bash
# Windows
set MODELSCOPE_CACHE=./models
# Linux/Mac
export MODELSCOPE_CACHE=./models
```

## Notes


- The model requires internet connection for initial model download
- Training outputs are saved with timestamps to avoid overwriting
- **PhenoLLM** generally has stronger generalization ability than **PhenoTagger** and can predict more results, but in certain cases a dictionary-based approach performs better. In practice, we combine PhenoLLM’s outputs with results from PhenoTagger’s dictionary module (dictionary matching means searching for entities from the HPO database within the sentence, labeling them when found, and in cases of overlap, keeping the longest match) to produce the final output.

---

