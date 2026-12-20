# Clinical Postpartum Triage: A Cascade NLP Architecture

A Medical Informatics project implementing and evaluating a **dual-stage cascade architecture** for triage prediction of postpartum patient messages, following the **Manchester Triage System (MTS)**.

The project compares fine-tuned deep learning models against a large language model (LLM) in a zero-shot setting.

> **Data note:** All data in this project is **synthetic**. The dataset contains 3,000 synthetic postpartum messages generated according to the Manchester Triage protocol. It contains no real patient data.

---

## Project Overview & Clinical Significance

Postpartum patient triage requires high sensitivity to critical signs while managing a high volume of low-urgency messages. Standard flat multi-class classifiers can fail on minority critical classes due to class imbalance.

To address this, the classification is structured as a **two-stage cascade**:

1. **Stage 1 (Binary Filter):** Separates incoming messages into **Routine (Level 0)** vs. **Urgent (Levels 1–3)**, using a sigmoid/BCE optimization layer.
2. **Stage 2 (Severity Regressor):** Places the urgent cases on a continuous severity scale optimized with **Mean Squared Error (MSE)** loss, so that missing a life-threatening case is penalized more heavily than a near miss.

---

## Clinical Risk Stratification (Manchester Triage Protocol)

The system maps eight postpartum clinical warning signs into three Manchester Triage levels, based on the medical literature:

* 🔴 **Level 3: Immediate / Life-Threatening**
    * `respiratory_warning` (acute shortness of breath, chest pain)
    * `bleeding_warning` (postpartum hemorrhage / severe bleeding)
    * `thromboembolism_warning` (suspected blood clot, unilateral hot/swollen calf)
* 🟠 **Level 2: Moderate / Urgent**
    * `infection_warning` (high fever, worsening surgical redness, sepsis risk)
    * `severe_pain` (acute unmanaged abdominal or pelvic pain)
* 🟢 **Level 1: Low Urgency / Routine**
    * `wound_problem` (incision or suture irritation/drainage issues)
    * `urinary_problem` (UTI symptoms, pain post-catheter)
    * `mood_disorder` (postpartum depression/anxiety red flags)

Level 0 represents routine messages with no warning signs.

---

## Model Architectures Compared

### 1. BioBERT Cascade (Pre-trained Transformer)
* **Base:** `dmis-lab/biobert-v1.1`, fine-tuned locally.
* **Pipeline:** Stage 1 operates as a binary filter (`num_labels=1` with sigmoid). Stage 2 functions as a regression layer optimized with MSE.
* **Regularization:** `load_best_model_at_end=True`, preventing overfitting beyond epoch 3.

### 2. Custom Bi-LSTM Cascade (Deep Learning Baseline)
* **Architecture:** Built from scratch in PyTorch, with a bidirectional LSTM layer (`hidden_dim=64`, `embedding_dim=128`).
* **Optimization:** Stage 1 uses `BCEWithLogitsLoss`; Stage 2 uses `MSELoss`.
* **Regularization:** Manual early stopping via a custom checkpointer at 4 epochs.

### 3. GPT-4o-mini (LLM Zero-Shot Baseline)
* **Methodology:** Direct 4-class classification using `response_format={"type": "json_object"}`.
* **Inference:** Zero-shot prompting with explicit embedded operational criteria, without local fine-tuning.

---

## Data & Methodology

All models share the same deterministic, stratified data setup:

* **Dataset:** 3,000 synthetic postpartum messages (see data note above)
* **Training set:** 60%
* **Validation set:** 15%
* **Test set:** 25% (750 messages, unseen during training)

---

## Results

Full-pipeline performance on the 750-message test set (Levels 0–3):

| Model | Accuracy | Macro F1 |
|---|---|---|
| GPT-4o-mini (zero-shot) | 0.98 | 0.98 |
| BioBERT cascade | 0.975 | 0.974 |
| Bi-LSTM cascade | 0.836 | 0.839 |

Stage-level detail:

* **BioBERT:** Stage 1 accuracy 0.979 (macro F1 0.970); Stage 2 MSE 0.009, rounded accuracy 0.995. Recall for the life-threatening Level 3 was 0.99.
* **Bi-LSTM:** Stage 1 accuracy 0.981 (macro F1 0.974); Stage 2 was the weak point, with MSE 0.158 and rounded accuracy 0.807.
* **GPT-4o-mini:** Per-level F1 ranged from 0.96 (Level 1) to 0.99 (Level 3), with Level 3 recall of 1.00.

**Takeaway:** The zero-shot LLM performed best overall, the fine-tuned BioBERT cascade was a close second, and the from-scratch Bi-LSTM lagged behind — mainly in severity grading (Stage 2), not in the routine/urgent filter. Because the data is synthetic, these results demonstrate the approach and the comparison methodology rather than real-world clinical performance.

Confusion matrices and learning curves are in the `PLOTS/` folder.

---

## Repository Structure

```text
├── DATA/
│   ├── data generation.ipynb               # Synthetic dataset generation
│   └── manchester_postpartum_triage_v1.xlsx # Synthetic dataset (3,000 messages)
├── MODELS/
│   ├── BERT NEW VER.ipynb                  # BioBERT cascade: fine-tuning & evaluation
│   ├── Bi-LSTM NEW VER.ipynb               # Bi-LSTM cascade: training & evaluation
│   └── Zero-Shot GPT-4.ipynb               # GPT-4o-mini zero-shot evaluation
├── PLOTS/
│   ├── bert_cascade_learning_curves.png
│   ├── bert_cascade_mse_confusion_matrix.png
│   ├── lstm_cascade_learning_curves.png
│   ├── lstm_cascade_mse_confusion_matrix.png
│   └── gpt_confusion_matrix.png
├── PRESENTAION/
│   └── presentation.pptx.pdf               # Project presentation
└── README.md
```

## Author

Noa Galanti
