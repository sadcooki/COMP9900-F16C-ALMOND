# Evaluation and Finetuning of Phenotype Concept Recognition Tools

This repository contains code and Docker environments for **evaluating** and **fine-tuning** Human Phenotype Ontology (HPO) concept recognition tools on a manually annotated gold-standard corpus.

We provide two independent modules:

- **PhenoTagger** (BioFormer backbone) — Gradio UI + batch tagging/evaluation utilities  
- **PhenoBERT** (`fastNLP` BERT stack; backbone depends on the weights you provide) — Gradio UI + NER/NEN evaluation utilities

> 📌 **Models & weights are not committed**. Please download them via the placeholders below and place them in the expected folders before running.

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Download Pre-trained Models](#download-pre-trained-models)
- [Run with Docker](#run-with-docker)
  - [PhenoTagger (port 7860)](#1-phenotagger-port-7860)
  - [PhenoBERT (port 7890)](#2-phenobert-port-7890)
- [Batch Inference & Evaluation](#batch-inference--evaluation)
  - [PhenoTagger](#phenotagger-batch--evaluation)
  - [PhenoBERT](#phenobert-batch--evaluation)
- [Fine-tuning (Optional)](#fine-tuning-optional)
- [Results & Outputs](#results--outputs)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Repository Structure

```
.
├── PhenoTagger/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── data/
│   │   └── distant_train_data/
│   ├── dict/
│   ├── ontology/
│   ├── src/
│   │   ├── tagui.py
│   │   ├── PhenoTagger_tagging.py
│   │   ├── PhenoTagger_eval.py
│   │   ├── PhenoTagger_training.py
│   │   ├── HPO_evaluation.py
│   │   └── ...
│   └── tests/
│
├── PhenoBert/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── phenoBert/phenobert/utils/gui.py
│   ├── evaluate_performance_ner.py
│   ├── evaluate_performance_nen.py
│   ├── predict_inference_only.py
│   ├── predict_with_converted_data.py
│   └── bioc_* converters
│
└── README.md
```

---

## Prerequisites

- Docker 20+ recommended
- 8–16GB RAM suggested (depending on model size)
- GPU is optional (current Dockerfiles are CPU-based; adapt as needed for CUDA)

---

## Download Pre-trained Models

### PhenoTagger (BioFormer backbone)
```
PhenoTagger/models/
├── bioformer-cased-v1.0/
└── bioformer_PT_v1.2.h5
```
- **BioFormer tokenizer/config:** [https://drive.google.com/drive/folders/1SouFTR-_LHKQrs4DDygjI3ivFlpCxu3A?usp=sharing](#)
- **`bioformer_PT_v1.2.h5` weights:** [https://drive.google.com/drive/folders/1SouFTR-_LHKQrs4DDygjI3ivFlpCxu3A?usp=sharing](#)

### PhenoBERT (backbone depends on the weights you use)
```
PhenoBert/models/
└── <your_phenobert_backbone_and_assets>
```
- **PhenoBERT (<SPECIFY_BACKBONE>):** [https://drive.google.com/drive/folders/1w98X7skCxY7Fazf1KjBxxPVB3TnDCXig?usp=drive_link](#)

---

## Run with Docker

**Start `bert-app`**
```bash
docker run --rm -it -p 7890:7890 bert-app
```
This launches the bert service (UI/API) on port 7890.

---

**Start `tagger-app`**  
In a new terminal window:
```bash
docker run --rm -it -p 7860:7860 tagger-app
```
This launches the Tagger service (UI/API) on port 7860.

---

### Access the Services
- Tagger Web UI: http://localhost:7860  
- BERT API: http://localhost:7890

---

## Run with terminal
**Start `tagger`** 
```bash
cd src
python tagui.py
```
**Start `bert`** 
```bash
cd phenoBert/phenobert/utils
python gui.py
```
---
- Tagger Web UI: http://localhost:7860  
- BERT API: http://localhost:7890

## How to Use PhenoTagger UI

1. Batch Tagging (BioFormer only)
INPUTDIR (ABSOLUTE PATH) – The folder containing your input text files for batch annotation. Paths must be absolute.

OUTPUTDIR (ABSOLUTE PATH) – The folder where annotation results will be saved. Paths must be absolute.

Negation – Enable or disable negation detection.

ML_Threshold – Set the model’s confidence threshold (default: 0.95).

Submit – Runs the annotation on all files in the input directory and writes the results to the output directory.

Clear – Resets all fields.

2. Single Sentence Tagging
Type your sentence here – Enter a single sentence for annotation.

Negation – Enable or disable negation detection for the sentence.

ML_Threshold – Set the confidence threshold for predictions.

Submit – Runs annotation and displays results in the output box.

Clear – Clears the input and output fields.

3. History
Displays the Last 10 Records of your tagged inputs and outputs.

Generate – Refreshes the displayed history.

Flag – Saves the current entry for later review.

Clear – Clears the history display (does not delete saved records).



## How to Use PhenoBERT UI
Interface guide:

Type text here
Enter a medical description (e.g., case reports, clinical symptoms) in this input box and click Annotate to run the model. The annotation results will be displayed in the Annotation results area below.

Annotation results
Shows the model’s Named Entity Recognition (NER) and Named Entity Normalization (NEN) output for the entered text.

Show Last 10
Displays the most recent 10 annotation records in the Last 10 Records section at the bottom, making it easy to review recent inputs and outputs.

Flag
Saves the current input and annotation results into the history for later review or manual curation.

Clear
Clears the current input and output fields.
## Evaluation

### PhenoTagger
```bash
cd src
python PhenoTagger_eval.py --devfile ../data/106dataset/merged_gold.tsv --modeltype bioformer --output ../data/106_eval_output
```

### PhenoBERT
```bash
python evaluate_performance_ner.py --gold_dir data/gold_corpus_ner --pred_dir data/predictions_ner --output results/phenobert_ner_report.txt
python evaluate_performance_nen.py --gold_dir data/gold_corpus_nen --pred_dir data/predictions_nen --output results/phenobert_nen_report.txt
```

---


## Results & Outputs

- UIs show interactive tagging results
- Evaluation scripts output strict/relaxed Precision, Recall, F1 to specified file

---

## Troubleshooting

- Ensure models are placed in correct folders before running
- Adjust `server_port` in `gui.py`/`tagui.py` if port conflicts occur
- Set `NLTK_DATA=/app/nltk_data` if running locally

---

## License

Provided for academic use within UNSW COMP99/3900 capstone.


# Installation Manual – Team Almond Project



## Docker version

### 1. Overview
This document provides instructions to install and run the Team Almond system using Docker Desktop.  
The system consists of two Docker images packaged together in a single compressed file:

- `tagger-app` – Phenotype tagging and entity recognition
- `bert-app` – BERT-based model inference  

Both are stored inside `almond_final.tar.gz`.

---

### 2. Prerequisites

#### 2.1 Hardware
- Disk Space: ≥ 50 GB free
- Internet: Required for downloading the image file

#### 2.2 Software
- **Docker Desktop** (latest version recommended)  
  Download: https://www.docker.com/products/docker-desktop  
  Install following the official guide for your OS
- **gzip utility**  
  - Linux/macOS: pre-installed  
  - Windows: available via WSL or install separately (if using `gunzip` command)

---

### 3. Download the Image File
Open the provided Google Drive link:  
[Google Drive Link] (Replace with actual link)  
https://drive.google.com/drive/folders/1w98X7skCxY7Fazf1KjBxxPVB3TnDCXig?usp=drive_link
Download all split archive parts:  
`almond_final.7z.001`, `almond_final.7z.002`, ..., `almond_final.7z.010`  
to a location with sufficient free disk space, e.g., `<your_download_path>`.

After downloading, use 7-Zip (or compatible tool) to extract **only** `almond_final.7z.001`.  
The tool will automatically combine the parts and produce `almond_final.tar.gz`.  

**Note:** Do not try to load the `.7z.001` file into Docker — you must first extract it to get `almond_final.tar.gz`, then follow Step 4.
---

### 4. Load the Docker Images

**IMPORTANT:**  
You must start Docker Desktop first:  
1. Launch Docker Desktop from your system (Start Menu for Windows, Launchpad for macOS)  
2. Wait until the bottom-left corner shows "Docker Engine is running"  
3. Then run one of the following commands depending on your environment

---

#### 4.1 Windows PowerShell / CMD
Windows does not include `gunzip` by default. If `gunzip` is not available, use the recommended second command.

```powershell
# If gzip is installed
gunzip -c <your_download_path>/almond_final.tar.gz | docker load

# Recommended (no gzip installation required)
docker load < <your_download_path>/almond_final.tar.gz
```

---

#### 4.2 WSL (Ubuntu or other Linux distributions)
Ensure WSL integration is enabled in Docker Desktop:  
Settings → Resources → WSL Integration → enable your distribution (e.g., Ubuntu)  

```bash
gunzip -c <your_download_path>/almond_final.tar.gz | docker load
```

If `gunzip` is not available:  
```bash
docker load < <your_download_path>/almond_final.tar.gz
```

---

#### 4.3 macOS
macOS Terminal has `gunzip` pre-installed.

```bash
gunzip -c <your_download_path>/almond_final.tar.gz | docker load
```

---

#### 4.4 Verify the Images
After loading, check:  
```bash
docker images
```

Expected output:  
```
REPOSITORY      TAG       IMAGE ID       SIZE
tagger-app      latest    xxxxxxxxxxxx   XXGB
bert-app        latest    xxxxxxxxxxxx   XXGB
```

---

### 5. Run the Containers

**Start `bert-app`**
```bash
docker run --rm -it -p 7890:7890 bert-app
```
This launches the bert service (UI/API) on port 7890.

---

**Start `tagger-app`**  
In a new terminal window:
```bash
docker run --rm -it -p 7860:7860 tagger-app
```
This launches the Tagger service (UI/API) on port 7860.

---

### 6. Access the Services
- Tagger Web UI: http://localhost:7860  
- BERT API: http://localhost:7890

---

### 7. Testing

**Run Tests in tagger-app**
```bash
docker run --rm -it tagger-app pytest -q PhenoTagger/tests
```

**Run Tests in bert-app**
```bash
docker run --rm -it bert-app pytest -q /app/phenoBert-zy/phenobert/tests
```

---

## GitHub version

### 1. Get the Source Code
```bash
# Clone the repo
git clone https://github.com/unsw-cse-comp99-3900/capstone-project-25t2-9900-f16c-almond.git
cd <your-repo>
```

Expected structure (simplified):
```
<your-repo>/
  PhenoBert/
    requirements.txt
    src/... (or app code)
    tests/...
  PhenoTagger/
    requirements.txt
    src/... or tagger/...
    tests/...
  README.md
```

---

### 2. Create Python Virtual Environments
We recommend separate venvs for `bert` and `tagger` to avoid dependency conflicts.

```bash
cd PhenoBert
python3 -m venv berten v
source .venv/bin/activate   # Windows WSL/macOS/Linux
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup.py
```

```bash
cd tagger
python3 -m venv taggerenv
source taggerenv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

### 3. Download Model
(No specific command provided; ensure model files are available for both services)

---

### 4. Run Services from Source

**Run bert**  
```bash
cd bert/phenoBert-zy/phenobert/utils
python gui.py
```
Then open browser: http://localhost:7890

---

**Run tagger**  
```bash
cd tagger/PhenoTagger/src
python tagui.py
```
Then open browser: http://localhost:7860
