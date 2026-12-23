AI-Based Online Plagiarism Detection System

Project Overview

This project detects potential plagiarism between multiple text documents using Natural Language Processing (NLP) and Machine Learning techniques.

Features

- Text normalization
- TF-IDF vectorization
- Word N-gram analysis
- Cosine similarity calculation
- Plagiarism threshold detection
- Automatic CSV report generation

Technologies Used

- Python
- Scikit-learn
- NLP
- TF-IDF
- Cosine Similarity

Installation

Install the required library:

pip install -r requirements.txt

How to Run

1. Place text documents in the project folder.
2. Open the terminal.
3. Run:

python app.py

4. View similarity percentages and detection results.
5. Open "plagiarism_report.csv" to see the generated report.

Output

The system compares text documents and displays:

- Document names
- Similarity percentage
- Detection status

A CSV report is automatically generated.

Conclusion

This project demonstrates how NLP and machine learning techniques can help identify potentially similar or duplicated text across multiple documents.