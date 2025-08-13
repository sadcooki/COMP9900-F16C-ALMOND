import os
import shutil
import random

# 1. Set the data set directory
root_dir = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\Annotations_BioC"

# 2. Collect all case folders with lwit or lwit.xml
all_folders = []
for folder in os.listdir(root_dir):
    folder_path = os.path.join(root_dir, folder)
    if os.path.isdir(folder_path):
        has_lwit = False
        for file in os.listdir(folder_path):
            if file.lower() == "lwit" or file.lower() == "lwit.xml":
                has_lwit = True
                break
        if has_lwit:
            all_folders.append(folder)
print(f"A total of {len(all_folders)} folders containing lwit were found.")

# 3. Split the dataset
random.seed(42)
random.shuffle(all_folders)
total = len(all_folders)
train_n = int(total * 0.7)
val_n = int(total * 0.2)
test_n = total - train_n - val_n

split_map = {
    "train_set": all_folders[:train_n],
    "val_set": all_folders[train_n:train_n+val_n],
    "test_set": all_folders[train_n+val_n:]
}

# 4. Copy only lwit to new folders
for set_name, folders in split_map.items():
    out_dir = os.path.join(root_dir, set_name)
    os.makedirs(out_dir, exist_ok=True)
    for folder in folders:
        src_folder = os.path.join(root_dir, folder)
        dst_folder = os.path.join(out_dir, folder)
        os.makedirs(dst_folder, exist_ok=True)
        lwit_copied = False
        for file in os.listdir(src_folder):
            if file.lower() == "lwit" or file.lower() == "lwit.xml":
                shutil.copy(os.path.join(src_folder, file), os.path.join(dst_folder, "lwit.xml"))
                lwit_copied = True
                break
        if not lwit_copied:
            print(f"Warning: {src_folder} lwit or lwit.xml not found")
    print(f"{set_name}: {len(folders)} folders have been copied, keeping only lwit.")

print("\nDone! Each case folder in train_set/ val_set/ test_set/ keeps only the lwit.xml file.")
