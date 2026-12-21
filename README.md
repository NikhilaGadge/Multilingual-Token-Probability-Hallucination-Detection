# Multilingual Hallucination Detection with Token Probabilities

Can we tell that an LLM answer is hallucinated just from the probabilities another LLM gives to its tokens? And does that still work outside English?

This project applies the token-probability method of [Quevedo et al. (2024)](https://api.semanticscholar.org/CorpusID:270123170) to three small multilingual models and compares **English** and **Hindi**.

**Main finding:** the method works well in English (neural network ROC AUC 0.86–0.88) but drops sharply in Hindi (0.62–0.69).

*Research project 1 (RP1), M.A. Linguistic Data Science, Ruhr-Universität Bochum, 2026.*

## Results

Test-set results on PsiloQA (balanced classes, so chance = 0.50). LR = logistic regression, NN = small dense neural network.

| Language | Evaluator model | LR accuracy | LR ROC AUC | NN accuracy | NN F1 | NN ROC AUC |
|---|---|---|---|---|---|---|
| English | Llama-3.2-3B-Instruct | 0.809 | 0.873 | **0.833** | **0.847** | **0.882** |
| English | Qwen2.5-3B-Instruct | 0.781 | 0.834 | 0.802 | 0.811 | 0.865 |
| English | Tiny Aya Global | 0.813 | 0.849 | 0.802 | 0.813 | 0.864 |
| Hindi | Llama-3.2-3B-Instruct | 0.558 | 0.533 | **0.661** | **0.672** | **0.689** |
| Hindi | Qwen2.5-3B-Instruct | 0.556 | 0.535 | 0.583 | 0.605 | 0.617 |
| Hindi | Tiny Aya Global | 0.539 | 0.539 | 0.592 | 0.633 | 0.633 |

Test set: 288 English and 360 Hindi answers.

- **English:** all three models separate hallucinated from correct answers well, even with a linear classifier.
- **Hindi:** logistic regression is close to chance. The neural network does better, but remains far below English.
- **Tokenization may play a part:** Hindi words are split into many more tokens than English words. This is a hypothesis, not a tested cause.

| Tokens per word | Llama-3.2-3B | Qwen2.5-3B | Tiny Aya |
|---|---|---|---|
| English | 1.36 | 1.41 | 1.43 |
| Hindi | 2.81 | 4.99 | 3.89 |

## Method

1. An evaluator LLM reads the Wikipedia passage, the question and the answer to be checked. It does not generate anything.
2. Four features are computed from the probabilities it assigns to the answer tokens.
3. A classifier predicts from these features whether the answer is hallucinated.

| Feature | Meaning |
|---|---|
| `mtp` | Lowest probability of any answer token |
| `avgtp` | Average probability of the answer tokens |
| `MDVTP` | Largest gap between the most likely token and the actual token |
| `MMDVP` | Smallest gap between the most likely and least likely token in the vocabulary |

**Classifiers:** logistic regression, and a dense network (64 hidden units, dropout 0.2, 1,000 epochs, Adam, learning rate 0.001). Features are standardized. The evaluator models are loaded in 4-bit.

## Data

[PsiloQA](https://huggingface.co/datasets/s-nlp/PsiloQA) contains 70,044 question-answer pairs in 14 languages, with hallucinated spans marked. An answer counts as hallucinated if it has at least one marked span.

About 89% of the answers are hallucinated, so each language was balanced by downsampling. The split is 80/20, stratified by label.

| Language | Total | Train | Test |
|---|---|---|---|
| English | 1,438 | 1,150 | 288 |
| Hindi | 1,800 | 1,440 | 360 |

## Repository

| Path | Content |
|---|---|
| `EN Llama.ipynb`, `EN Qwen.ipynb`, `EN Aya.ipynb` | English experiments |
| `HI_Llama.ipynb`, `HI Qwen.ipynb`, `HI Aya.ipynb` | Hindi experiments |
| `HaluEval.ipynb` | Unfinished; contains no HaluEval results yet |
| `Train-Test Split/` | Extracted features from earlier experiments (HaluBench, RAGTruth) |
| `Archiv/` | Original code by Quevedo et al. and earlier experiments |

## How to run

1. Open a notebook in Google Colab with a GPU (the experiments used an A100).
2. Log in to Hugging Face. Llama 3.2 requires accepting Meta's licence first.
3. Set `LANGUAGE_FILTER` in the first cell to `"en"` or `"hi"`.
4. Run the cells up to the "Results" section. PsiloQA is downloaded automatically.

## Limitations

- The test sets are small, and each result comes from a single random split.
- Dropout was still active when the neural network was scored on the test set, so the NN figures contain some noise and may change slightly on a re-run. The logistic regression figures are not affected.
- Questions about the same Wikipedia article can appear in both train and test.
- For Hindi with Tiny Aya, a few very long answers were skipped during training.

## Credits

The method and the original code come from:

> Ernesto Quevedo, Jorge Yero, Rachel Koerner, Pablo Rivas, Tomas Cerny (2024). *Detecting Hallucinations in Large Language Model Generation: A Token Probability Approach.*

The original code is under the MIT License (see `Archiv/LICENSE`).

**Added in this project:** the PsiloQA experiments, the evaluator models Llama 3.2, Qwen2.5 and Tiny Aya, the English-Hindi comparison and the tokenizer analysis.
