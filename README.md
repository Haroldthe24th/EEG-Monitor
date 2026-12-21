# EEG Epileptic Seizure Detection (LSTM)

A lightweight binary classification project using a 2-layer LSTM in PyTorch to detect active epileptic seizures from 1-second EEG time-series recordings,
Since the dataset is well separated, a compact LSTM structure is able to achieve high F1 score (0.92) and 99% recall 

---

## Approach & Pipeline
1. **Data Splitting:** Stratified **70 / 15 / 15** train / validation / test split
2. **Pr-eprocessing:** Normalized with `RobustScaler` to account for extreme outliers in EEG signals
   * 2-layer `nn.LSTM` (`input_size=1`, `hidden_size=64`, `dropout=0.2`)
   * Final-timestep hidden representation → `Dropout(0.2)` → `Linear(64, 1)`
4. **Training Strategy:**
   * `BCEWithLogitsLoss` with `pos_weight=4.0` to account for the 1 to 4 class imbalance and penalize false negatives. 
   * `Adam` optimizer (`lr=0.01`), `ReduceLROnPlateau` scheduler, and early stopping (`patience=50`) tracking validation F1.
5. **Real world tuning:** Since the price of missing a seizure is far higher than detecting a false seizure, ROC curve is used to tune the recall to 99% at the price of more false positives.

---

## Results

| Metric | Score |
| :--- | :--- |
| **Best Validation F1** (default threshold) | `0.92` |
| **Validation FPR @ 99% Recall** | `8.33%%` |
| **Test Recall** (tuned threshold) | `99%` |
| **Test Precision** (tuned threshold) | `66%` |
| **Test F1** (tuned threshold) | `0.79` |
