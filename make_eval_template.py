import csv

questions = [
    ("What is the standard deviation?", "answerable"),
    ("What is variance?", "answerable"),
    ("What is the interquartile range?", "answerable"),
    ("What is a trimmed mean?", "answerable"),
    ("What is the median absolute deviation?", "answerable"),
    ("What is a percentile?", "answerable"),
    ("How is the median different from the mean?", "answerable"),
    ("Why is the median robust to outliers?", "answerable"),
    ("Why do we divide by n - 1 when computing variance?", "answerable"),
    ("Why is the standard deviation easier to interpret than variance?", "answerable"),
    ("What is a weighted mean and when is it used?", "answerable"),
    ("What does a boxplot show?", "answerable"),
    ("What is a frequency table?", "answerable"),
    ("How is a histogram different from a bar chart?", "answerable"),
    ("What does a correlation coefficient of +1 mean?", "answerable"),
    ("What is an outlier?", "answerable"),
    ("Why is the standard deviation almost twice the MAD in the state population example?", "answerable"),
    ("Who won the 2018 football world cup?", "unanswerable"),
    ("How does backpropagation work?", "unanswerable"),
    ("What is the capital of Australia?", "unanswerable"),
]

with open("eval_set.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "question", "type", "expected_answer", "source", "page"])
    for i, (q, t) in enumerate(questions, start=1):
        expected = "I don't know" if t == "unanswerable" else ""
        writer.writerow([i, q, t, expected, "", ""])

print("Saved eval_set.csv")