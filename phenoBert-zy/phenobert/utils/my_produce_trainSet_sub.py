import os
from util import HPOTree

# ========== 1. 输入和输出路径 ==========
train_txt = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\train_my_fixed.txt"
train_source_output = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\train_source"
os.makedirs(train_source_output, exist_ok=True)

# ========== 2. 加载 HPO 本体树 ==========
hpo_tree = HPOTree()
layer1_list = hpo_tree.layer1
layer1_dict = {l1: [] for l1 in layer1_list}
not_found = []
total_lines = 0

# ========== 3. 遍历训练数据并分组 ==========
with open(train_txt, encoding="utf-8") as f:
    for line in f:
        if not line.strip() or "\t" not in line:
            continue
        phrase, hpo = line.strip().split("\t")
        total_lines += 1

        # 替换 alt_id（如果有）
        if hpo in hpo_tree.alt_id_dict:
            hpo = hpo_tree.alt_id_dict[hpo]

        # 查找 HPO 对应的一级分层
        l1s = hpo_tree.getLayer1HPOByHPO(hpo)
        if not l1s:
            not_found.append(hpo)
            continue

        for l1 in l1s:
            if l1 in layer1_dict:
                layer1_dict[l1].append(f"{phrase}\t{hpo}")

# ========== 4. 编号写入 train_0.txt ~ train_24.txt ==========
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
    print(f"✔ train_{idx}.txt ({l1})：{len(items)} 条")
    file_count += 1
    sample_count += len(items)

# ========== 5. 汇总信息 ==========
print(f"\n✅ 总共处理原始短语数：{total_lines}")
print(f"✅ 成功生成 {file_count} 个 Layer1 训练子集，共 {sample_count} 条样本")
if not_found:
    print(f"⚠ 警告：有 {len(set(not_found))} 个 HPO ID 无法找到 Layer1，示例：{list(set(not_found))[:10]}")
# ========== 6. 哪些 Layer1 层没有数据 ==========
print("\n❗ 未生成文件的 Layer1 层（无样本）:")
for idx, l1 in enumerate(layer1_list):
    if not layer1_dict[l1]:
        print(f"✘ train_{idx}.txt 对应 Layer1 ID: {l1} 没有任何数据")
