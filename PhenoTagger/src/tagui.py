import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import sys
import os

sys.path.append(os.path.abspath('src'))

def run_tagging():
    from PhenoTagger_tagging import phenotagger_tag
    infolder = infolder_var.get()
    outfolder = outfolder_var.get()
    model_type = model_type_var.get()
    negation = negation_var.get()
    threshold = float(threshold_var.get())
    para_set = {
        'model_type': model_type,
        'onlyLongest': True,
        'abbrRecog': True,
        'negation': negation,
        'ML_Threshold': threshold,
    }
    try:
        phenotagger_tag(infolder, para_set, outfolder)
        messagebox.showinfo("success", f"result: {outfolder}")
    except Exception as e:
        messagebox.showerror("failed", str(e))

# =============== ner dependencies ===============
from nn_model import bioTag_CNN, bioTag_BERT
from dic_ner import dic_ont
from tagging_text import bioTag

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ontfiles = {
    'dic_file': os.path.join(SCRIPT_DIR, 'dict', 'noabb_lemma.dic'),
    'word_hpo_file': os.path.join(SCRIPT_DIR, 'dict', 'word_id_map.json'),
    'hpo_word_file': os.path.join(SCRIPT_DIR, 'dict', 'id_word_map.json')
}

para_set_interactive = {
    'onlyLongest': True,
    'abbrRecog': True,
    'negation': False,
    'ML_Threshold': 0.95
}
_model_cache = {}

def load_model(model_type):
    if model_type in _model_cache:
        return _model_cache[model_type]
    model_type = model_type.lower()
    para_set_interactive['model_type'] = model_type

    if model_type == 'cnn':
        vocabfiles = {
        'w2vfile': os.path.join(SCRIPT_DIR, 'models', 'bio_embedding_intrinsic.d200'),
        'charfile': os.path.join(SCRIPT_DIR, 'dict', 'char.vocab'),
        'labelfile': os.path.join(SCRIPT_DIR, 'dict', 'lable.vocab'),
        'posfile': os.path.join(SCRIPT_DIR, 'dict', 'pos.vocab')
    }

        modelfile = os.path.join(SCRIPT_DIR, 'models', 'cnn_PT_v1.2.h5')
        nn_model = bioTag_CNN(vocabfiles)
    elif model_type == 'bioformer':
        vocabfiles = {
            'labelfile': os.path.join(SCRIPT_DIR, 'dict', 'lable.vocab'),
            'checkpoint_path': os.path.join(SCRIPT_DIR, 'models', 'bioformer-8L'),
            'lowercase': False
        }
        modelfile = os.path.join(SCRIPT_DIR, 'models', 'bioformer_PT_v1.2.h5')
        nn_model = bioTag_BERT(vocabfiles)
    elif model_type == 'pubmedbert':
        vocabfiles = {
            'labelfile': os.path.join(SCRIPT_DIR, 'dict', 'lable.vocab'),
            'checkpoint_path': os.path.join(SCRIPT_DIR, 'models', 'BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext'),
            'lowercase': True
        }
        modelfile = os.path.join(SCRIPT_DIR, 'models', 'pubmedbert_PT_v1.2.h5')
        nn_model = bioTag_BERT(vocabfiles)
    elif model_type == 'biobert':
        vocabfiles = {
            'labelfile': os.path.join(SCRIPT_DIR, 'dict', 'lable.vocab'),
            'checkpoint_path': os.path.join(SCRIPT_DIR, 'models', 'biobert-base-cased-v1.2'),
            'lowercase': False
        }
        modelfile = os.path.join(SCRIPT_DIR, 'models', 'biobert_PT_v1.2.h5')
        nn_model = bioTag_BERT(vocabfiles)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    nn_model.load_model(modelfile)
    _model_cache[model_type] = nn_model
    return nn_model

biotag_dic_cache = None
def get_biotag_dic():
    global biotag_dic_cache
    if biotag_dic_cache is None:
        biotag_dic_cache = dic_ont(ontfiles)
    return biotag_dic_cache

def run_interactive_ner():
    sentence = single_input_var.get()
    model_type = single_model_type_var.get()
    para_set_interactive['negation'] = single_negation_var.get()
    para_set_interactive['ML_Threshold'] = float(single_threshold_var.get())
    if not sentence.strip():
        messagebox.showwarning("Warn", "Input sentence is empty.")
        return
    output_text_interactive.configure(state="normal")
    output_text_interactive.delete(1.0, tk.END)
    try:
        model = load_model(model_type)
        biotag_dic = get_biotag_dic()
        result = bioTag(
            sentence, biotag_dic, model,
            onlyLongest=para_set_interactive['onlyLongest'],
            abbrRecog=para_set_interactive['abbrRecog'],
            Threshold=para_set_interactive['ML_Threshold']
        )
        if result:
            for ele in result:
                start, end = int(ele[0]), int(ele[1])
                mention = sentence[start:end]
                hpo_id = ele[2]
                score = float(ele[3])
                output_text_interactive.insert(tk.END, f" - [{start}-{end}] \"{mention}\" => {hpo_id} (score: {score:.3f})\n")
        else:
            output_text_interactive.insert(tk.END, "No phenotype entities detected.")
    except Exception as e:
        output_text_interactive.insert(tk.END, f"ERROR: {e}")
    output_text_interactive.configure(state="disabled")

# ========================= ui ==========================
root = tk.Tk()
root.title("PhenoTagger GUI")
root.minsize(500, 350)

tab_control = ttk.Notebook(root)
tab_batch = ttk.Frame(tab_control)
tab_single = ttk.Frame(tab_control)
tab_control.add(tab_batch, text='directory tagging')
tab_control.add(tab_single, text='sentence tagging')
tab_control.pack(expand=1, fill="both")

# ========== dir Tab ==========
# auto fix column width
tab_batch.grid_columnconfigure(1, weight=1)
tk.Label(tab_batch, text="input DIR:").grid(row=0, column=0, sticky="e", padx=5, pady=5)
infolder_var = tk.StringVar()
tk.Entry(tab_batch, textvariable=infolder_var).grid(row=0, column=1, sticky="ew", padx=5, pady=5)
tk.Button(tab_batch, text="choose", command=lambda: infolder_var.set(filedialog.askdirectory())).grid(row=0, column=2, padx=5, pady=5)

tk.Label(tab_batch, text="output DIR:").grid(row=1, column=0, sticky="e", padx=5, pady=5)
outfolder_var = tk.StringVar()
tk.Entry(tab_batch, textvariable=outfolder_var).grid(row=1, column=1, sticky="ew", padx=5, pady=5)
tk.Button(tab_batch, text="choose", command=lambda: outfolder_var.set(filedialog.askdirectory())).grid(row=1, column=2, padx=5, pady=5)

tk.Label(tab_batch, text="model:").grid(row=2, column=0, sticky="e", padx=5, pady=5)
model_type_var = tk.StringVar(value="pubmedbert")
tk.OptionMenu(tab_batch, model_type_var, "cnn", "bioformer", "pubmedbert", "biobert").grid(row=2, column=1, sticky="ew", padx=5, pady=5)

tk.Label(tab_batch, text="Negation:").grid(row=3, column=0, sticky="e", padx=5, pady=5)
negation_var = tk.BooleanVar(value=True)
tk.Checkbutton(tab_batch, variable=negation_var).grid(row=3, column=1, sticky="w", padx=5, pady=5)

tk.Label(tab_batch, text="ML_Threshold:").grid(row=4, column=0, sticky="e", padx=5, pady=5)
threshold_var = tk.StringVar(value="0.95")
tk.Entry(tab_batch, textvariable=threshold_var).grid(row=4, column=1, sticky="ew", padx=5, pady=5)

tk.Button(tab_batch, text="Annotate", command=run_tagging).grid(row=5, column=1, pady=10, sticky="ew")

# ========== sentence Tab ==========
tab_single.grid_columnconfigure(1, weight=1)
tk.Label(tab_single, text="Input Sentence:").grid(row=0, column=0, sticky="e", padx=5, pady=10)
single_input_var = tk.StringVar()
tk.Entry(tab_single, textvariable=single_input_var, width=60).grid(row=0, column=1, sticky="ew", padx=5, pady=10)

tk.Label(tab_single, text="model:").grid(row=1, column=0, sticky="e", padx=5, pady=5)
single_model_type_var = tk.StringVar(value="pubmedbert")
tk.OptionMenu(tab_single, single_model_type_var, "cnn", "bioformer", "pubmedbert", "biobert").grid(row=1, column=1, sticky="ew", padx=5, pady=5)

tk.Label(tab_single, text="Negation:").grid(row=2, column=0, sticky="e", padx=5, pady=5)
single_negation_var = tk.BooleanVar(value=False)
tk.Checkbutton(tab_single, variable=single_negation_var).grid(row=2, column=1, sticky="w", padx=5, pady=5)

tk.Label(tab_single, text="ML_Threshold:").grid(row=3, column=0, sticky="e", padx=5, pady=5)
single_threshold_var = tk.StringVar(value="0.95")
tk.Entry(tab_single, textvariable=single_threshold_var).grid(row=3, column=1, sticky="ew", padx=5, pady=5)

tk.Label(tab_single, text="Result:").grid(row=4, column=0, sticky="ne", padx=5, pady=5)
output_text_interactive = tk.Text(tab_single, width=60, height=10, state="disabled")
output_text_interactive.grid(row=4, column=1, padx=5, pady=5, sticky="ew")

tk.Button(tab_single, text="Annotate", command=run_interactive_ner).grid(row=5, column=1, pady=10, sticky="ew")

root.mainloop()
