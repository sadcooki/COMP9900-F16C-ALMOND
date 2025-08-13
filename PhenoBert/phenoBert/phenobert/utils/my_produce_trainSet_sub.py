import os
from util import HPOTree

# ========== 1. Input and output paths ==========
train_txt = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\train_my_fixed.txt"
train_source_output = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\train_source"
os.makedirs(train_source_output, exist_ok=True)

# ========== 2. Loading the HPO ontology tree ============
hpo_tree = HPOTree()
layer1_list = hpo_tree.layer1
layer1_dict = {l1: [] for l1 in layer1_list}
not_found = []
total_lines = 0

# ========== 3. Traverse the training data and group it ===========
with open(train_txt, encoding="utf-8") as f:
    for line in f:
        if not line.strip() or "\t" not in line:
            continue
        phrase, hpo = line.strip().split("\t")
        total_lines += 1

# Replace alt_id (if any)
        if hpo in hpo_tree.alt_id_dict:
            hpo = hpo_tree.alt_id_dict[hpo]

# Find the corresponding first-level stratification of HPO
        l1s = hpo_tree.getLayer1HPOByHPO(hpo)
        if not l1s:
            not_found.append(hpo)
            continue

        for l1 in l1s:
            if l1 in layer1_dict:
                layer1_dict[l1].append(f"{phrase}\t{hpo}")

# ========== 4. Write number to train_0.txt ~ train_24.txt ===========
file_count = 0
sample_count = 0
for idx, l1 in enumerate(layer1_list):
    items = layer1_dict[l1]
    if not items:
        continue
    out_path = os.path.join(train_source_output, f"train_{idx}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")
    print(f"✔ train_{idx}.txt ({l1}): {len(items)} samples")
    file_count += 1
    sample_count += len(items)

# ========== 5. Summary information ============
print(f"\nTotal number of raw phrases processed: {total_lines}")
print(f" Successfully generated {file_count} Layer1 training subsets, with a total of {sample_count} samples")
if not_found:
    print(f" Warning: {len(set(not_found))} HPO IDs could not be found in Layer1, examples: {list(set(not_found))[:10]}")
# ========== 6. Which Layer1 layers have no data ============
print("\n Layer1 layers with no generated files (no samples):")
for idx, l1 in enumerate(layer1_list):
    if not layer1_dict[l1]:
        print(f" train_{idx}.txt corresponds to Layer1 ID: {l1} has no data")
