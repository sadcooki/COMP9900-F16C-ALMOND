import os
import shutil
import random

# 1. 设定数据集总目录（替换为你自己的路径）
root_dir = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\Annotations_BioC"

# 2. 收集所有有 lwit 或 lwit.xml 的病例文件夹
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
print(f"共找到{len(all_folders)}个含lwit的文件夹。")

# 3. 划分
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

# 4. 只复制lwit到新文件夹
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
            print(f"警告：{src_folder} 没有找到 lwit 或 lwit.xml")
    print(f"{set_name}: {len(folders)} 个文件夹已复制，只保留 lwit。")

print("\n完成！train_set/ val_set/ test_set/ 中每个病例文件夹下只保留 lwit.xml 文件。")
