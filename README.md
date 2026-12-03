# NEXUS AI — Customer Support Ticket Classifier

A small, runnable machine-learning prototype that categorizes customer support messages into **delivery**, **refund**, **billing**, and **technical support**.

## What it demonstrates
- Text preprocessing and feature extraction with TF-IDF.
- Supervised text classification using Logistic Regression.
- A held-out train/test evaluation.
- An interactive Streamlit interface with predicted category and class probabilities.

## Demo
Run locally using the instructions below. Add a screenshot or a short screen recording to this repository after testing the app.

## Project structure
```text
nexus-ai/
├── app.py
├── sample_tickets.csv
├── requirements.txt
└── README.md
```

## Run locally
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Dataset and evaluation
`sample_tickets.csv` contains a small hand-written illustrative dataset created for this prototype. The app uses a stratified 75/25 train/test split with a fixed random seed and reports held-out accuracy.

**Important limitation:** the dataset is intentionally small and is not representative of real customer-support traffic. The reported metric is only a demonstration of the evaluation workflow, not a production-quality benchmark. Replace the sample data with a larger, appropriately licensed dataset and use a separate, representative test set before deployment.

## Current scope
This repository is an ML classification prototype. It does **not** yet include RAG, generative AI responses, multi-agent automation, real customer records, or refund/payment integrations. Those are possible future extensions and should only be described as implemented after they are built and tested.

## Future improvements
1. Train and compare Naive Bayes, Logistic Regression, and a transformer model.
2. Add a larger public customer-support dataset with license attribution.
3. Add sentiment analysis and confidence-based human review.
4. Add a document-grounded RAG assistant with source citations.
5. Add FastAPI endpoints, persistence, tests, and deployment monitoring.

## Author
Add your name, GitHub profile, and contact links here.
