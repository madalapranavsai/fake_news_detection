# Fake News Detection — Bidirectional LSTM

A deep learning model that classifies news articles as real or fake using a Bidirectional LSTM built with TensorFlow/Keras, trained on the WELFake dataset (~72,000 articles).

## Overview

This project builds an end-to-end NLP pipeline — from raw text preprocessing to a trained binary classifier — to detect fake news articles. The model combines title and body text, applies regex-based normalization, and feeds tokenized sequences into a stacked Bidirectional LSTM network.

**Test Accuracy: 95.4%**

## Dataset

- **Source:** [WELFake Dataset](https://www.kaggle.com/datasets) (Kaggle)
- **Size:** ~72,000 labeled news articles
- **Labels:** Binary (0 = real, 1 = fake)
- Title and text fields are concatenated before preprocessing.

## Approach

### 1. Preprocessing
- Lowercasing
- URL removal
- Non-word character stripping
- Whitespace normalization

### 2. Tokenization
- Keras `Tokenizer` with a 10,000-word vocabulary
- Sequences padded/truncated to a fixed length of 256 tokens

### 3. Model Architecture
```
Embedding(10000, 32)
→ Bidirectional(LSTM(64, return_sequences=True))
→ Bidirectional(LSTM(16))
→ Dense(64, activation='relu')
→ Dropout(0.5)
→ Dense(1)  # logits, sigmoid via BinaryCrossentropy(from_logits=True)
```

### 4. Training
- Loss: Binary Crossentropy (from logits)
- Optimizer: Adam (lr=1e-4)
- Batch size: 30
- Early stopping on validation loss (patience=2)
- 10 epochs (with early stopping)

## Results

| Metric | Score |
|---|---|
| Test Accuracy | 95.4% |
| Validation Accuracy | ~95.5% |
| Test Loss | 0.132 |

Evaluation includes a confusion matrix, precision, and recall analysis on the held-out test set.

## Tech Stack

- **Framework:** TensorFlow / Keras
- **Data processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Metrics:** Scikit-learn

## Project Structure

```
fake_news_detection/
├── bilstm-fakenews.ipynb   # Full training & evaluation notebook
└── README.md
```

## How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/madalapranavsai/fake_news_detection.git
   cd fake_news_detection
   ```
2. Install dependencies:
   ```bash
   pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
   ```
3. Download the [WELFake dataset](https://www.kaggle.com/datasets) and update the file path in the notebook.
4. Run `bilstm-fakenews.ipynb` in Jupyter or Kaggle.

## Future Improvements

- Experiment with pretrained embeddings (GloVe/Word2Vec) or transformer-based models (BERT/DistilBERT)
- Add k-fold cross-validation
- Deploy as an API endpoint for real-time inference
- Expand to multi-class classification (satire, misleading, fabricated, etc.)

## License

MIT
