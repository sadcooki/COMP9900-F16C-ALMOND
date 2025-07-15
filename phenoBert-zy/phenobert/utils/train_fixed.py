import os

# 原始训练集路径
input_path = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\train_my.txt"

# 输出修复后的文件路径
output_path = input_path.replace(".txt", "_fixed.txt")

fixed_lines = []

with open(input_path, "r", encoding="utf-8") as fin:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        if "\t" not in line:
            # 自动补全 HPO 为 None
            fixed_lines.append(f"{line}\tNone")
        else:
            fixed_lines.append(line)

# 写入新文件
with open(output_path, "w", encoding="utf-8") as fout:
    for line in fixed_lines:
        fout.write(line + "\n")

print(f"✅ 修复完成！共处理 {len(fixed_lines)} 行，修复后文件已保存为：\n{output_path}")
