# Naive Bayes Text Classifier

A text classification model that categorizes news articles into 20 topics using Multinomial Naive Bayes and TF-IDF vectorization, built on the classic 20 Newsgroups dataset.

## Overview

This project trains a Naive Bayes classifier to predict the topic of a piece of text — ranging from politics and religion to sports, autos, and tech — by learning word frequency patterns from ~18,000 labeled newsgroup posts.

## How it works

1. **Data**: Loaded the 20 Newsgroups dataset (20 categories, e.g. `rec.autos`, `sci.space`, `talk.politics.guns`) via scikit-learn.
2. **Vectorization**: Converted raw text into numerical features using `TfidfVectorizer`, which weighs words by importance across documents rather than raw frequency.
3. **Model**: Trained a `MultinomialNB` classifier — well suited for discrete word-count-style features like TF-IDF scores.
4. **Pipeline**: Combined vectorization and classification into a single scikit-learn `Pipeline` for clean training and inference.
5. **Evaluation**: Generated a confusion matrix heatmap to visualize prediction accuracy across all 20 categories.

## Example predictions

```python
predict_category("Jesus Christ")
# → 'soc.religion.christian'

predict_category("Ferrari just made an electric car")
# → 'rec.autos'
```

## Tech stack

- Python
- scikit-learn (`MultinomialNB`, `TfidfVectorizer`, `Pipeline`)
- pandas / NumPy
- Matplotlib & Seaborn (confusion matrix visualization)

## Why Multinomial Naive Bayes

Multinomial NB assumes features represent counts or frequencies — which fits TF-IDF scores naturally, since each value reflects how often (and how distinctively) a word appears in a document. This makes it a standard, effective baseline for text classification tasks like this one.

## Run it yourself

```bash
pip install scikit-learn pandas matplotlib seaborn
jupyter notebook Naive_Bayes.ipynb
```

## Dataset

[20 Newsgroups dataset](http://qwone.com/~jason/20Newsgroups/) — a classic benchmark dataset for text classification, fetched directly via `sklearn.datasets.fetch_20newsgroups`.
