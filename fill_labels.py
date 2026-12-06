import csv

labels = [
    "y", "n", "n",
    "y", "y", "y",
    "y", "y", "y",
    "y", "y", "n",
    "n", "y", "n",
    "n", "y", "y",
    "y", "n", "n",
    "y", "y", "n",
    "y", "n", "n",
    "n", "n", "n",
]

with open("search_results.csv", newline="", encoding="utf-8-sig") as f:
    rows = list(csv.reader(f))

header, data = rows[0], rows[1:]
assert len(data) == len(labels), f"{len(data)} rows but {len(labels)} labels"

for row, label in zip(data, labels):
    while len(row) < 7:
        row.append("")
    row[6] = label

with open("search_results_labeled.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(data)

print("Saved search_results_labeled.csv")