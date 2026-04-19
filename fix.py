input_path = "data/readability_level.csv"
output_path = "data/original_250.csv"

fixed_lines = []

with open(input_path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        line = line.strip()

        if i == 0:
            fixed_lines.append("text,label")
            continue

        # Split from RIGHT → last comma is label separator
        parts = line.rsplit(",", 1)

        if len(parts) != 2:
            continue  # skip broken lines

        text, label = parts

        # Wrap text in quotes to preserve commas
        fixed_line = f'"{text}",{label}'
        fixed_lines.append(fixed_line)

with open(output_path, "w", encoding="utf-8") as f:
    for line in fixed_lines:
        f.write(line + "\n")

print("✅ Fixed CSV saved as readability_fixed.csv")