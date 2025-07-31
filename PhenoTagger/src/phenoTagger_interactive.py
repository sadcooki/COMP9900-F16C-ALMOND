import os
import re
import tensorflow as tf

from nn_model import bioTag_CNN, bioTag_BERT
from dic_ner import dic_ont
from tagging_text import bioTag

# set paths
ontfiles = {
    'dic_file': '../dict/noabb_lemma.dic',
    'word_hpo_file': '../dict/word_id_map.json',
    'hpo_word_file': '../dict/id_word_map.json'
}

# global parameters
para_set = {
    'onlyLongest': True,
    'abbrRecog': True,
    'negation': False,  
    'ML_Threshold': 0.95
}

# set GPU memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except:
        pass

# load_model 
def load_model(model_type):
    model_type = model_type.lower()
    para_set['model_type'] = model_type

    if model_type == 'cnn':
        vocabfiles = {
            'w2vfile': '../models/bio_embedding_intrinsic.d200',
            'charfile': '../dict/char.vocab',
            'labelfile': '../dict/lable.vocab',
            'posfile': '../dict/pos.vocab'
        }
        modelfile = '../models/cnn_PT_v1.2.h5'
        nn_model = bioTag_CNN(vocabfiles)

    elif model_type == 'bioformer':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/bioformer-8L/',
            'lowercase': False
        }
        modelfile = '../models/bioformer_PT_v1.2.h5'
        nn_model = bioTag_BERT(vocabfiles)

    elif model_type == 'pubmedbert':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext/',
            'lowercase': True
        }
        modelfile = '../models/pubmedbert_PT_v1.2.h5'
        nn_model = bioTag_BERT(vocabfiles)

    elif model_type == 'biobert':
        vocabfiles = {
            'labelfile': '../dict/lable.vocab',
            'checkpoint_path': '../models/biobert-base-cased-v1.2/',
            'lowercase': False
        }
        modelfile = '../models/biobert_PT_v1.2.h5'
        nn_model = bioTag_BERT(vocabfiles)

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    print(f"Loading model '{model_type}' from {modelfile}")
    nn_model.load_model(modelfile)
    return nn_model

# annotation function
def annotate_text(input_text, model, biotag_dic):
    tag_result = bioTag(
        input_text,
        biotag_dic,
        model,
        onlyLongest=para_set['onlyLongest'],
        abbrRecog=para_set['abbrRecog'],
        Threshold=para_set['ML_Threshold']
    )

    annotations = []
    for ele in tag_result:
        start, end = int(ele[0]), int(ele[1])
        mention = input_text[start:end]
        hpo_id = ele[2]
        score = float(ele[3])
        annotations.append({
            'mention': mention,
            'start': start,
            'end': end,
            'HPO_ID': hpo_id,
            'score': score
        })

    return annotations

# interactive mode
if __name__ == "__main__":
    print("Welcome to PhenoTagger Interactive NER")
    print("Available models: cnn | bioformer | pubmedbert | biobert")

    while True:
        model_type = input("Please select model type: ").strip().lower()
        if model_type in ['cnn', 'bioformer', 'pubmedbert', 'biobert']:
            break
        else:
            print("Invalid model. Please enter one of: cnn, bioformer, pubmedbert, biobert")

    # load the selected model
    model = load_model(model_type)
    biotag_dic = dic_ont(ontfiles)

    print("\nPhenoTagger is ready. Enter your biomedical sentence (type 'exit' to quit):")

    while True:
        user_input = input("\nInput: ").strip()
        if user_input.lower() == 'exit':
            break
        if not user_input:
            continue

        result = annotate_text(user_input, model, biotag_dic)
        if result:
            print("Entities found:")
            for r in result:
                print(f" - [{r['start']}-{r['end']}] \"{r['mention']}\" => {r['HPO_ID']} (score: {r['score']:.3f})")
        else:
            print("No phenotype entities detected.")
