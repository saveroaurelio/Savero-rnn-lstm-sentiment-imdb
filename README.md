# Sentiment Analysis of Movie Reviews using RNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1y4FEuTYc_CTc5xEBNJVa12miBKROHomw)

A comparison of **SimpleRNN** and **LSTM** for binary sentiment classification on the IMDB movie review dataset.

---

## 1. Introduction

Recurrent Neural Networks (RNNs) are designed for sequential data, where the order of elements carries meaning. A standard RNN processes a sequence one step at a time and passes a hidden state forward, but it struggles with long sequences because of the **vanishing gradient problem**.

**Long Short-Term Memory (LSTM)** networks address this limitation with a *cell state* and three gates (forget, input, output) that control what information is kept, added, or exposed. This lets them capture long-range dependencies.

In this project, both architectures are implemented on a real-world text classification task and their performance is compared.

## 2. Case Description

**Problem:** Automatic sentiment analysis of user reviews.

Platforms such as IMDB, Amazon, Tokopedia, and Google Play receive thousands to millions of reviews daily. Reading them manually is impractical, yet businesses need to understand customer satisfaction. The goal is to **automatically classify each review as positive or negative**.

**Why RNN/LSTM:** Text is sequential and word order determines meaning. "The movie was not good" and "The movie was good" differ by one word but have opposite sentiment. Recurrent models read words in order while carrying context forward.

## 3. Data Description

**Dataset:** IMDB Large Movie Review Dataset (Maas et al., 2011, Stanford)
**Source:** https://ai.stanford.edu/~amaas/data/sentiment/ (loaded via `tensorflow.keras.datasets.imdb`)

| Property | Value |
|---|---|
| Total reviews | 50,000 |
| Training set | 25,000 |
| Test set | 25,000 |
| Labels | 0 = negative, 1 = positive (balanced 50:50) |
| Vocabulary used | 10,000 most frequent words |
| Sequence length | 200 tokens (truncated or padded) |

**Preprocessing:** reviews arrive as sequences of integer word indices. They are padded or truncated to a fixed length of 200 tokens, and 20% of the training set is held out for validation.

## 4. Performance Analysis

**Model architecture** (identical except for the recurrent layer):

```
Embedding(10000, 64) -> [SimpleRNN(64) | LSTM(64)] -> Dropout(0.3) -> Dense(1, sigmoid)
```

Training setup: Adam optimizer, binary cross-entropy loss, batch size 128, 5 epochs.

### Results


| Model | Test Accuracy | Test Loss |
|---|---|---|
| SimpleRNN | 0.7630 |0.7698 |
| LSTM | 0.8153 | 0.5430 |

**LSTM classification report:**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Negative |  0.76 | 0.93 | 0.83 |
| Positive |  0.91 | 0.70 | 0.79 |

### Analysis

Overall accuracy: 0.82 (macro-average F1 = 0.81) on 25,000 test samples.

- **LSTM outperforms SimpleRNN.** LSTM reached 81.53% test accuracy compared to 76.30% for SimpleRNN, a gain of about 5 percentage points. Its test loss is also lower (0.5430 vs 0.7698). This is consistent with theory: LSTM's gates and cell state help retain information across the 200-token sequences, while SimpleRNN suffers from vanishing gradients.
- **The LSTM is biased toward the negative class.** Recall for Negative reviews is high (0.93) but only 0.70 for Positive reviews. Precision shows the opposite pattern (0.76 for Negative, 0.91 for Positive). In other words, the model tends to label reviews as negative, so about 30% of positive reviews are misclassified as negative. The confusion matrix shows the same imbalance.
- **Limitations.** Reviews are truncated to 200 tokens, so sentiment expressed at the end of long reviews is lost. Embeddings are learned from scratch rather than pretrained, and training lasted only 5 epochs with a single run, so results may vary slightly between runs.
- **Possible improvements:** Bidirectional LSTM, GRU, pretrained embeddings (GloVe), longer sequences, early stopping with tuned hyperparameters, or Transformer-based models such as BERT.

## 5. Coding

Full implementation: [`RNN_LSTM_Sentiment_IMDB.ipynb`](RNN_LSTM_Sentiment_IMDB.ipynb)

Key code:

```python
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE, MAXLEN = 10000, 200

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
x_train = pad_sequences(x_train, maxlen=MAXLEN, padding="post", truncating="post")
x_test  = pad_sequences(x_test,  maxlen=MAXLEN, padding="post", truncating="post")

def build_model(rnn_layer, name):
    model = models.Sequential([
        layers.Embedding(VOCAB_SIZE, 64, input_length=MAXLEN),
        rnn_layer,
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ], name=name)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

rnn_model  = build_model(layers.SimpleRNN(64), "SimpleRNN")
lstm_model = build_model(layers.LSTM(64), "LSTM")

lstm_model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.2)
```

### How to run

1. Click the **Open in Colab** badge at the top, or upload the notebook to [Google Colab](https://colab.research.google.com).
2. Select **Runtime → Run all**.

## References

- Maas, A. et al. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL.
- Hochreiter, S. & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation.
