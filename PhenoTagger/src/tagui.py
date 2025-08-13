import gradio as gr
import os
import nltk
from pathlib import Path

# Path constants
SRC_DIR = Path(__file__).resolve().parent          # /app/PhenoTagger/src
ROOT_DIR = SRC_DIR.parent                          # /app/PhenoTagger

# NLTK Resource path
nltk.data.path.append('/app/nltk_data')

required_resources = {
    'punkt': 'tokenizers/punkt',
    'averaged_perceptron_tagger': 'taggers/averaged_perceptron_tagger',
    'wordnet': 'corpora/wordnet',
    'stopwords': 'corpora/stopwords',
    'words': 'corpora/words',
    'maxent_ne_chunker': 'chunkers/maxent_ne_chunker',
    'omw-1.4': 'corpora/omw-1.4'
}
for resource, path in required_resources.items():
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, download_dir=os.path.join(os.path.expanduser('~'), 'nltk_data'))

from PhenoTagger_tagging import phenotagger_tag
from nn_model import bioTag_CNN, bioTag_BERT
from dic_ner import dic_ont
from tagging_text import bioTag

# ========= History cache =========
history_list = []

# ========= Batch tagging=========
def run_tagging(infolder, outfolder, negation, threshold):
    para_set = {
        'model_type': 'bioformer', 
        'onlyLongest': True,
        'abbrRecog': True,
        'negation': negation,
        'ML_Threshold': threshold,
    }
    old_cwd = os.getcwd()
    try:
        os.chdir(str(SRC_DIR))  # Make sure that relative paths ../dict etc are available
        phenotagger_tag(infolder, para_set, outfolder)
        return f"Success! Output written to: {outfolder}"
    except Exception as e:
        return f"Error: {e}"
    finally:
        os.chdir(old_cwd)

# ========= Dependency initialization (absolute path)=========
ontfiles = {
    'dic_file': str(ROOT_DIR / 'dict' / 'noabb_lemma.dic'),
    'word_hpo_file': str(ROOT_DIR / 'dict' / 'word_id_map.json'),
    'hpo_word_file': str(ROOT_DIR / 'dict' / 'id_word_map.json'),
}
biotag_dic_cache = None
_model_cache = {}

# ========= bioformer =========
def load_model(_ignored=None):
    if 'bioformer' in _model_cache:
        return _model_cache['bioformer']
    vocabfiles = {
        'labelfile': str(ROOT_DIR / 'dict' / 'lable.vocab'),
        'checkpoint_path': str(ROOT_DIR / 'models' / 'bioformer-cased-v1.0'),
        'lowercase': False
    }
    modelfile = str(ROOT_DIR / 'models' / 'bioformer_PT_v1.2.h5')
    nn_model = bioTag_BERT(vocabfiles)
    nn_model.load_model(modelfile)
    _model_cache['bioformer'] = nn_model
    return nn_model

def get_biotag_dic():
    global biotag_dic_cache
    if biotag_dic_cache is None:
        biotag_dic_cache = dic_ont(ontfiles)
    return biotag_dic_cache

# ========= Single sentence mark =========
def run_interactive_ner(sentence, negation, threshold):
    if not sentence.strip():
        return "Input is empty"
    try:
        model = load_model()                
        biotag_dic = get_biotag_dic()
        result = bioTag(
            sentence, biotag_dic, model,
            onlyLongest=True,
            abbrRecog=True,
            Threshold=threshold
        )
        if result:
            output = []
            for ele in result:
                start, end = int(ele[0]), int(ele[1])
                mention = sentence[start:end]
                hpo_id = ele[2]
                score = float(ele[3])
                output.append(f"[{start}-{end}] \"{mention}\" => {hpo_id} (score: {score:.3f})")
            output_text = "\n".join(output)
        else:
            output_text = "No phenotype entities detected."

        # Record history (up to 10 items)
        history_list.append(f"【INPUT】{sentence}\n【OUTPUT】\n{output_text}\n")
        if len(history_list) > 10:
            history_list.pop(0)

        return output_text
    except Exception as e:
        return f"ERROR: {e}"

# ========= History View =========
def show_history():
    if not history_list:
        return "No history records."
    return "\n\n".join(history_list[::-1]) # Latest in front

# ========= Gradio interface =========
batch_tab = gr.Interface(
    fn=run_tagging,
    inputs=[
        gr.Textbox(label="INPUTDIR(ABSOLUTE PATH)", value=str(ROOT_DIR / "example" / "input")),
        gr.Textbox(label="OUTPUTDIR(ABSOLUTE PATH)", value=str(ROOT_DIR / "example" / "output")),
        gr.Checkbox(label="Negation", value=True),
        gr.Number(label="ML_Threshold", value=0.95)
    ],
    outputs="text",
    title="Batch File Tagging (BioFormer only)",
)

single_tab = gr.Interface(
    fn=run_interactive_ner,
    inputs=[
        gr.Textbox(label="Type your sentence here", lines=2, placeholder="type..."),
        gr.Checkbox(label="Negation", value=False),
        gr.Number(label="ML_Threshold", value=0.95)
    ],
    outputs="text",
    title="Single Sentence Tagging (BioFormer only)"
)

history_tab = gr.Interface(
    fn=show_history,
    inputs=[],
    outputs="text",
    title="History (Last 10 Records)"
)

# ========= start up =========
gr.TabbedInterface(
    [batch_tab, single_tab, history_tab],
    ["Batch Tagging", "Single Sentence Tagging", "History"]
).launch(server_name="0.0.0.0", server_port=7860)
