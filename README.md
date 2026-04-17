# Sequence Modeling — RNN, GRU, and Seq2Seq

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red?logo=pytorch)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![NLP](https://img.shields.io/badge/NLP-Seq2Seq-green)

Three-part deep learning project building recurrent sequence models
from scratch — character-level language modeling with vanilla RNN,
GRU gate ablation study, and English-to-French neural machine
translation with BLEU evaluation.

## Live Project Report
Full results, training curves, and generated text samples:
**https://sadhanageddam27.github.io/sequence-modeling-rnn-gru-seq2seq/**

---

## Project Structure

    sequence-modeling-rnn-gru-seq2seq/
    ├── Part_1_RNN/
    │   └── RNN.ipynb              # Vanilla RNN from scratch
    ├── Part2_GRU/
    │   └── GRU.ipynb              # Full GRU + gate ablation study
    └── Part3_Seq2Seq/
        ├── Seq2Seq_part1.ipynb    # Encoder-decoder with hyperparameter search
        ├── Seq2seq_part2.ipynb    # Masked vs unmasked loss comparison
        ├── train.en               # English training corpus
        └── train.fr               # French training corpus

---

## What This Project Covers

### Part 1 — Vanilla RNN from Scratch
Implemented character-level RNN manually using raw weight matrices
on the Time Machine dataset (H.G. Wells).

    h_t = tanh(X_t * W_xh + h_{t-1} * W_hh + b_h)
    o_t = h_t * W_hq + b_q

Tested 4 hyperparameter configurations:

| Hidden | Steps | LR | Epochs | Val Perplexity |
|--------|-------|----|--------|---------------|
| 32 | 32 | 1.0 | 20 | **16.33** best |
| 64 | 50 | 0.5 | 20 | — |
| 128 | 64 | 0.1 | 30 | — |
| 256 | 100 | 0.05 | 50 | — |

### Part 2 — GRU with Gate Ablation Study
Built a full GRU from scratch, then isolated each gate to measure
its individual contribution to sequence quality.

Three configurations tested across hidden sizes 32, 128, 256:
- Full GRU: both reset + update gates active
- Reset gate only: update gate disabled
- Update gate only: reset gate disabled

Key finding: update gate alone produces degenerate repetitive output.
Reset gate alone generates diverse but incoherent text. Only the full
GRU combining both gates produces coherent phrases — confirming both
gates are necessary for effective sequence modeling.

### Part 3 — Seq2Seq English to French Translation
GRU-based encoder-decoder architecture with teacher forcing (ratio=0.8),
trained on an English-French parallel corpus with BLEU evaluation.

Part 1 — hyperparameter search across 4 configurations:

| emb_dim | hid_dim | layers | BLEU | Perplexity |
|---------|---------|--------|------|-----------|
| 64 | 128 | 1 | 0.0022 | 7.406 |
| 128 | 256 | 2 | 0.0022 | 6.961 |
| 256 | 512 | 3 | **0.0215** | **6.430** |
| 512 | 1024 | 4 | 0.0022 | — |

Part 2 — masked vs unmasked loss comparison.
Masked loss improves BLEU from 0.0180 to 0.0356 at best config —
masking prevents optimization of pad tokens and forces focus on real targets.

---

## Results Summary

| Model | Task | Best Metric |
|-------|------|------------|
| Vanilla RNN | Character LM | PPL 16.33 |
| Full GRU | Character LM | Loss 1.425 |
| Seq2Seq Part 1 | EN to FR | BLEU 0.0215 |
| Seq2Seq Part 2 masked | EN to FR | BLEU 0.0356 |

---

## Setup and Usage

    git clone https://github.com/sadhanageddam27/sequence-modeling-rnn-gru-seq2seq.git
    cd sequence-modeling-rnn-gru-seq2seq
    pip install torch spacy nltk d2l jupyter matplotlib
    python -m spacy download en_core_web_sm
    python -m spacy download fr_core_news_sm
    jupyter notebook

---

## Tech Stack
Python · PyTorch · spaCy · NLTK · d2l · Jupyter · Matplotlib

## Topics
`deep-learning` `pytorch` `rnn` `gru` `seq2seq` `nlp`
`machine-translation` `bleu` `teacher-forcing` `python`
