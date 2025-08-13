import os

# Original training set path
input_path = r"F:\unsw\COMP9900\PhenoBert-github\capstone-project-25t2-9900-f16c-almond\PhenoBERT\phenobert\data\train_my.txt"

# Output the repaired file path
output_path = input_path.replace(".txt", "_fixed.txt")

fixed_lines = []

with open(input_path, "r", encoding="utf-8") as fin:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        if "\t" not in line:
# Automatic completion of HPO to None
            fixed_lines.append(f"{line}\tNone")
        else:
            fixed_lines.append(line)

# Write to a new file
with open(output_path, "w", encoding="utf-8") as fout:
    for line in fixed_lines:
        fout.write(line + "\n")

print(f"Repair is complete! Co-processing of {len(fixed_lines)} lines, the file has been saved as: \n{output_path}")
