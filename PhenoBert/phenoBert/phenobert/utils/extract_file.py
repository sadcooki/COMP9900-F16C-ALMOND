import os
import xml.etree.ElementTree as ET

base_dir = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\Annotations_BioC"
output_dir = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data"
sets = ["train_set", "val_set", "test_set"]

def extract_annos(lwit_path):
    res = []
    tree = ET.parse(lwit_path)
    root = tree.getroot()
    for annotation in root.iter('annotation'):
        phrase, hpo_url = None, None
        for child in annotation:
            if child.tag == 'text':
                phrase = child.text.strip()
            elif child.tag == 'infon' and child.attrib.get('key') == 'HPOterm':
                hpo_url = child.text.strip()
        if phrase and hpo_url:
            hpo_id = hpo_url.split('/')[-1].replace('_', ':')
            res.append(f"{phrase}\t{hpo_id}")
    return res

def extract_fulltext(lwit_path):
    tree = ET.parse(lwit_path)
    root = tree.getroot()
    return " ".join(child.text.strip() for sentence in root.iter('sentence') for child in sentence if child.tag == 'text')

# Merge and output
for set_name in sets:
    data_dir = os.path.join(base_dir, set_name)
    all_annos = []
    fulltexts = []
    for folder in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, folder)
        if os.path.isdir(folder_path):
            lwit_path = None
            for file in os.listdir(folder_path):
                if file.lower() in ("lwit", "lwit.xml"):
                    lwit_path = os.path.join(folder_path, file)
                    break
            if lwit_path:
                all_annos.extend(extract_annos(lwit_path))
                if set_name == "test_set":
                    fulltexts.append(extract_fulltext(lwit_path))
# Save the tag txt
    txt_name = set_name.replace("_set", "") + ".txt"
    out_txt_path = os.path.join(output_dir, txt_name)
    with open(out_txt_path, "w", encoding="utf-8") as f:
        for line in all_annos:
            f.write(line + "\n")
    print(f"{out_txt_path} has been generated, containing the {len(all_annos)} label.")
# Extra output of original text of test set
    if set_name == "test_set":
        out_raw_path = os.path.join(output_dir, "test_raw.txt")
        with open(out_raw_path, "w", encoding="utf-8") as f:
            for text in fulltexts:
                f.write(text + "\n\n")
        print(f"{out_raw_path} The original text of all test set cases has been saved. ")
