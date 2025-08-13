# -*- coding: utf-8 -*-
"""
Evaluate pretrained PhenoTagger model
"""

import argparse
import os
import tensorflow as tf
from nn_model import bioTag_CNN, bioTag_BERT
from dic_ner import dic_ont
from tagging_text import bioTag
from evaluate import general_corpus

# GPU settings
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)

def run_eval(devfile, devout, model, biotag_dic):
    with open(devfile, 'r', encoding='utf-8') as fin:
        all_dev = fin.read().strip().split('\n\n')
    with open(devout, 'w', encoding='utf-8') as fout:
        for doc in all_dev:
            lines = doc.split('\n')
            if len(lines) < 2:
                print("Warning: doc with insufficient lines:", repr(doc))
                continue
            pmid = lines[0]
            text = lines[1] if len(lines) > 1 else ""
            dev_result = bioTag(text,biotag_dic,model,onlyLongest=True,Threshold=0.95)
            fout.write(pmid + '\n' + lines[1] + '\n')
            for ele in dev_result:
                fout.write(f"{ele[0]}\t{ele[1]}\t{text[int(ele[0]):int(ele[1])]}\t{ele[2]}\t{ele[3]}\n")
            fout.write('\n')
    return general_corpus(devout, devfile)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pretrained PhenoTagger model")
    parser.add_argument('--devfile', '-d', required=True, help="Path to development set (.tsv/.conll)")
    parser.add_argument('--modeltype', '-m', default='pubmedbert', choices=['cnn', 'bioformer', 'biobert', 'pubmedbert'], help="Model type (default: pubmedbert)")
    parser.add_argument('--output', '-o', default='../data/106_eval_output/', help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    devout = os.path.join(args.output, f"{args.modeltype}_eval_out.tsv")

    # Ontology dictionary
    ontfiles = {
        'dic_file': '../dict1/noabb_lemma.dic',
        'word_hpo_file': '../dict1/word_id_map.json',
        'hpo_word_file': '../dict1/id_word_map.json'
    }
    biotag_dic = dic_ont(ontfiles)

    # Select model and model path
    if args.modeltype == 'cnn':
        vocabfiles = {
            'w2vfile': '../models/bio_embedding_intrinsic.d200',
            'charfile': '../dict/char.vocab',
            'labelfile': '../dict/lable.vocab',
            'posfile': '../dict/pos.vocab'
        }
        model_path = '../models/cnn_PT_v1.2.h5'
        model = bioTag_CNN(vocabfiles)
    elif args.modeltype == 'bioformer':
        vocabfiles = {
            'labelfile': '../dict1/lable.vocab',
            'checkpoint_path': '../models/bioformer-cased-v1.0/',
            'lowercase': False
        }
        model_path = '../newmodels/bioformer_PT_v1.2.h5'
        model = bioTag_BERT(vocabfiles)
    elif args.modeltype == 'pubmedbert':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext/',
            'lowercase': True
        }
        model_path = '../models/pubmedbert_PT_v1.2.h5'
        model = bioTag_BERT(vocabfiles)
    elif args.modeltype == 'biobert':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/biobert-base-cased-v1.2/',
            'lowercase': False
        }
        model_path = '../models/biobert_PT_v1.2.h5'
        model = bioTag_BERT(vocabfiles)
    else:
        raise ValueError(f"Unknown modeltype: {args.modeltype}")

    print(f"Loading model weights from {model_path}")
    model.model.load_weights(model_path)

    print("Evaluating model...")
    avg_f1 = run_eval(args.devfile, devout, model, biotag_dic)
    print(f"Average F1 Score: {avg_f1:.4f}")
