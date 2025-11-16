# Smadex Hackathon – Fast FAISS KNN Buyer & Revenue Prediction

**One-liner:**  
**A zero-aware, two-headed FAISS KNN model that predicts buyer probability and buyer-only average revenue separately, then multiplies both for fast, accurate revenue prediction.**

---

## 🚀 Overview

This repository implements a **non-parametric**, **FAISS-accelerated** KNN solution to predict **7-day in-app purchase revenue (`iap_revenue_d7`)**, based only on install-time features and behavior signals.

Instead of training a model, we:
1. Build a FAISS Approximate KNN index.
2. For each test user, retrieve their nearest neighbors.
3. Compute:
   - **Head 1:** Probability of being a buyer  
   - **Head 2:** Expected revenue *given that* the user is a buyer  
4. Multiply both heads → final prediction.

This method is:
- Extremely fast  
- Highly scalable  
- Interpretable  
- Zero-training  
- Robust to nonlinear feature interactions  

---

## 🧠 Two-Headed Prediction Logic (Core Idea)

Let:
- `buyer_d7` ∈ {0,1}
- `iap_revenue_d7` ∈ ℝ+

Given a test sample `x`, FAISS returns K nearest neighbors.

### **Head 1 — Buyer Probability**
P(buyer | x) = mean( buyer_d7 of KNN )

markdown
Copy code

### **Head 2 — Zero-Aware Buyer Revenue**
Zero purchases are excluded:

buyer_iaps = iap_revenue_d7 of neighbors where revenue > 0
E[iap | buyer] = mean(buyer_iaps)

markdown
Copy code

### **Final Prediction**
prediction = P(buyer | x) * E[iap | buyer]

yaml
Copy code

This:
- Avoids zero-inflation
- Improves signal quality
- Handles skewed revenue distribution
- Automatically adapts to clusters of paying users

---

## 📁 Folder Structure

.
├── knn/
│ ├── scaler.pkl
│ ├── target_encoder.pkl
│ ├── categorical_features.pkl
│ ├── numerical_features.pkl
│ ├── dict_cols_to_explode.pkl
│ ├── category_list_columns.pkl
│ ├── numerical_missing_flags.pkl
│ ├── all_features.pkl
│ ├── X_train_matrix.pkl
│ ├── y_train_vector.pkl
│ ├── mean_iap_revenue_d7.pkl
│ └── ...
├── train/
│ └── train/datetime=/...
├── test/
│ └── test/datetime=/...
├── submission.csv
└── main.py

yaml
Copy code
