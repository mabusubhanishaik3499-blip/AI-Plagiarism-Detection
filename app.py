import os
import re
import csv
from datetime import datetime
from itertools import combinations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Project settings
TEXT_FOLDER = "."
THRESHOLD = 30.0


# 2. Text normalization
def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# 3. Load text documents
def load_documents():
    documents = {}

    for filename in os.listdir(TEXT_FOLDER):
        if filename.endswith(".txt") and filename != "report.txt":
            filepath = os.path.join(TEXT_FOLDER, filename)

            with open(filepath, "r", encoding="utf-8") as file:
                documents[filename] = normalize_text(file.read())

    return documents


# 4. Generate plagiarism report
def check_plagiarism():
    documents = load_documents()

    if len(documents) < 2:
        print("Please add at least two text files.")
        return

    filenames = list(documents.keys())
    texts = [documents[name] for name in filenames]

    if not any(texts):
        print("The text files are empty.")
        return

    # TF-IDF with word N-grams
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english"
    )

    vectors = vectorizer.fit_transform(texts)

    # Cosine similarity
    similarity_matrix = cosine_similarity(vectors)

    results = []

    print("\n===== AI PLAGIARISM DETECTION REPORT =====")

    for i, j in combinations(range(len(filenames)), 2):
        score = similarity_matrix[i][j] * 100

        if score >= THRESHOLD:
            status = "Potential Plagiarism"
        else:
            status = "Low Similarity"

        result = (
            filenames[i],
            filenames[j],
            round(score, 2),
            status
        )

        results.append(result)

        print("\nDocument 1:", filenames[i])
        print("Document 2:", filenames[j])
        print("Similarity:", str(round(score, 2)) + "%")
        print("Status:", status)

    # 5. Save results as CSV report
    report_name = "plagiarism_report.csv"

    with open(report_name, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Document 1",
            "Document 2",
            "Similarity Percentage",
            "Detection Status"
        ])

        writer.writerows(results)

    print("\n========================================")
    print("Total comparisons:", len(results))
    print("Report saved as:", report_name)
    print("Detection completed successfully!")


# 6. Run project
if __name__ == "__main__":
    check_plagiarism()