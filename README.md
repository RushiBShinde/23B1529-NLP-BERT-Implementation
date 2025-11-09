# BERT From Scratch: Implementation Details

This repository contains a from-scratch implementation of a simplified BERT model in PyTorch, built to replicate the core components of the paper *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (Devlin et al., 2018).

## Project Objectives

The objective was to build and train a simplified BERT model from scratch, adhering to the following:

* **Architecture:** Implement an encoder-only Transformer.
* **Input:** Implement the 3-part input embeddings (Token, Position, Segment).
* **Pre-training Tasks:** Implement the Masked Language Modeling (MLM) and Next Sentence Prediction (NSP) heads.
* **Training:** Train the model jointly on both tasks using the WikiText-2 dataset.
* **Demonstration:** Show MLM predictions and report NSP accuracy.

## Model Architecture

The model is a 4-layer Transformer encoder stack with a hidden size of 256 and 8 attention heads, a simplified version of BERT-Base.

The core principle is bidirectional context, achieved by processing the entire input sequence at once via self-attention.

### 1. Input Embeddings (BertInputEmbeddings)

The input representation for each token is the sum of three distinct embeddings:

* **Token Embeddings:** A standard embedding layer mapping vocab size to hidden size.
* **Position Embeddings:** A learned embedding that injects ordinal information, as the self-attention mechanism is position-agnostic.
* **Segment Embeddings:** A two-token embedding (A or B) to distinguish between the first and second sentences for the NSP task.

The forward method sums these three vectors: `embeddings = token_embeds + pos_embeds + segment_embeds`, followed by Layer Normalization and Dropout.

### 2. Transformer Encoder (BertEncoderLayer)

The model core is a stack of 4 identical encoder layers. Each layer consists of two sub-modules:

1.  **Multi-Head Self-Attention (MultiHeadSelfAttention):**
    * **Approach:** This module implements scaled dot-product attention. Input embeddings are linearly projected into Query (Q), Key (K), and Value (V) matrices.
    * The attention scores are computed using the formula:
        $$Attention(Q,K,V)=softmax(\begin{matrix}QK^{T}\\ d_{k}\end{matrix})V$$
    * This is performed across 8 "heads" in parallel, and the results are concatenated and passed through a final linear layer.
    * This allows the model to build a contextual representation for each token by attending to all other tokens in the sequence.

2.  **Feed-Forward Network (FeedForwardNetwork):**
    * A simple, position-wise two-layer fully-connected network with a GELU activation in between:
        * `Linear (hidden_size, ff_hidden_size) - GELU`
        * `Linear (ff_hidden_size, hidden_size)`
    * Each sub-module employs a residual connection and layer normalization: `x = LayerNorm(x + SubModule(x))`, which is critical for stabilizing training in deep networks.

### 3. Pre-training Heads

The model is trained via two simultaneous tasks, with dedicated output heads:

1.  **Masked Language Modeling (MLM) (MaskedLanguageModelHead):**
    * **Task:** Predict the original identity of randomly masked tokens.
    * **Head:** A linear decoder that takes the final encoder output for all tokens and projects it from hidden size to vocab size. The weights of this decoder are tied to the input token embedding matrix.
    * **Loss:** Cross-Entropy loss is computed only on the masked token positions.

2.  **Next Sentence Prediction (NSP) (NextSentencePredictionHead):**
    * **Task:** Binary classification on whether sentence B is the true next sentence for sentence A.
    * **Head:** A simple binary classifier that takes the final hidden state of the first `[CLS]` token, passes it through a Tanh-activated pooler layer, and then to a `Linear (hidden_size, 2)` layer.
    * **Loss:** Cross-Entropy loss on the (IsNext, NotNext) logits.

## Data & Training Pipeline

### Data (WikiText-2)

The `wikitext-2-v1` corpus is loaded via the HuggingFace `datasets` library. The raw text is segmented into individual sentences using `nltk.sent_tokenize`.

### Pre-training Data Approach

1.  **BertPretrainingDataset (\_\_getitem\_\_):**
    * This class is responsible for generating NSP pairs.
    * For any given sentence A (at index `i`), it has a 50% probability of selecting the actual next sentence B (`sentences[i+1]`) as a positive (IsNext) pair.
    * It has a 50% probability of selecting a random sentence from the corpus as a negative (NotNext) pair.

2.  **collate\_fn & Dynamic Masking:**
    * This function receives a batch of `(sent_a, sent_b, nsp_label)` tuples.
    * It tokenizes the pairs using the `BertTokenizer` into the `[CLS] A [SEP] B [SEP]` format.
    * **Dynamic Masking:** It calls the `mask_tokens` function on the tokenized batch. This function corrupts 15% of non-special tokens according to the 80/10/10 rule:
        * 80% replaced with `[MASK]`
        * 10% replaced with a random token
        * 10% remain unchanged
    * This dynamic approach ensures the model sees a different set of masks in every epoch.

### Training

The model was trained for 3 epochs on a Kaggle T4 GPU.

The final loss for backpropagation is the sum of the two task losses: `total_loss = mlm_loss + nsp_loss`

## Results

### 1. Next Sentence Prediction (NSP) Accuracy

**NSP Accuracy (800 validation samples): 54.37%**

**Analysis:** A random-guess baseline is 50%. The 54.37% accuracy, while low, indicates the model has successfully learned a signal for sentence coherence beyond random chance, which is the expected outcome for a small model with limited training.

### 2. Masked Language Modeling (MLM) Predictions

**Input:** `The capital of France is [MASK].`
**Top 5 Predictions:**
1.  .
2.  .
3.  the
4.  and
5.  a

**Input:** `My [MASK] is a software engineer.`
**Top 5 Predictions:**
1.  .
2.  .
3.  =
4.  the
5.  a

**Analysis:** The model does not predict semantically correct tokens (e.g., "Paris"). This is expected. After only 3 epochs, the model has converged on predicting the most statistically probable tokens in the dataset (stopwords and punctuation). This confirms the MLM loss mechanism is functional, but significantly more training is required to learn complex semantic relationships.

## Conclusion

This project successfully implements the BERT architecture, data processing pipeline (NSP pairing and dynamic MLM), and joint training loss from scratch. The results confirm the model is learning on both tasks.
