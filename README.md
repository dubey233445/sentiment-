# Sentiment Analysis & NLP Pipeline

This project demonstrates a complete classical NLP + Machine Learning pipeline for sentiment analysis using the IMDB movie reviews dataset (and can be easily extended). The core workflow lives in the notebook `senti.ipynb`.

## Contents
- NLP preprocessing demo (Tokenization → Stopword Removal → Stemming → Lemmatization) on a custom paragraph
- IMDB dataset loading with automatic column inference
- Text cleaning & normalization
- Train/test split (stratified)
- TF-IDF feature extraction (uni + bi-grams)
- Model training: Logistic Regression & Multinomial Naive Bayes
- Model selection by accuracy & evaluation (Accuracy, Classification Report, Confusion Matrix, ROC curve)
- Inference helper for new text
- Artifact persistence: `sentiment_model.joblib`, `tfidf_vectorizer.joblib`

## Folder / Key Files
| Path | Purpose |
|------|---------|
| `senti.ipynb` | Main notebook with full pipeline. |
| `IMDB Dataset.csv` | Sentiment dataset (large CSV, not committed if > GitHub limits). |
| `sentiment_model.joblib` | Trained best model (created after running notebook). |
| `tfidf_vectorizer.joblib` | Fitted TF-IDF vectorizer. |
| `requirements.txt` | Minimal dependencies (extend as needed). |

## Getting Started
### 1. Environment Setup
Create/activate a virtual environment (example for PowerShell on Windows):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install scikit-learn seaborn matplotlib joblib
```
(If `nltk` resources are missing, the notebook will auto-download them.)

### 2. Add Dataset
Place `IMDB Dataset.csv` at the project root (same directory as the notebook). The notebook attempts to infer the text and label columns (e.g., `review`, `sentiment`). Labels are mapped to binary: 1 = positive, 0 = negative.

### 3. Run the Notebook
Open `senti.ipynb` and execute cells top to bottom. You can skip the dataset-loading cell because the cleaning cell auto-loads if necessary.

### 4. Outputs Generated
After training completes, you should see:
- Performance summary for both models
- Confusion matrix heatmap
- ROC curve (Logistic Regression)
- Saved artifacts: `sentiment_model.joblib`, `tfidf_vectorizer.joblib`

### 5. Quick Inference (After Running Notebook)
You can load and use the model in a Python shell:
```python
import joblib
from pathlib import Path
import re

model = joblib.load('sentiment_model.joblib')
tfidf = joblib.load('tfidf_vectorizer.joblib')

def clean_text(t):
    t = t.lower()
    t = re.sub(r"<br\\s*/?>", " ", t)
    t = re.sub(r"[^a-zA-Z']", " ", t)
    t = re.sub(r"\\s+", " ", t).strip()
    return t

sample = "The film was visually stunning but emotionally hollow."
vec = tfidf.transform([clean_text(sample)])
pred = model.predict(vec)[0]
print('Prediction:', 'Positive' if pred==1 else 'Negative')
```

## Pipeline Overview
1. **NLP Demo:** Illustrates token transformations side-by-side.
2. **Loading:** Flexible detection of text + sentiment columns.
3. **Cleaning:** Lowercasing, HTML `<br>` removal, stripping non-letters, whitespace normalization.
4. **Vectorization:** TF-IDF with max 20k features, uni/bi-grams, `min_df=3`.
5. **Models:** Two fast baselines to compare; logistic regression often yields higher AUC.
6. **Evaluation:** Accuracy plus richer metrics; confusion matrix & ROC for visual inspection.
7. **Persistence:** Reusable artifacts for deployment or further experimentation.

## Customization Ideas
| Enhancement | Description |
|-------------|-------------|
| Hyperparameter Tuning | Use `GridSearchCV` or `RandomizedSearchCV` for Logistic Regression C, penalty, etc. |
| Class Imbalance | If extending to imbalanced data, add class weights or resampling. |
| Additional Models | Try Linear SVM (`LinearSVC`), Gradient Boosting, or LightGBM. |
| Deep Learning | Replace TF-IDF with embeddings + LSTM/GRU or Transformers (e.g., Hugging Face). |
| Explainability | Add SHAP or LIME explanations for predictions. |
| Deployment | Wrap prediction logic in FastAPI or Streamlit using saved artifacts. |

## Reproducibility Notes
- Random seed set in train/test split (`random_state=42`). For full determinism, also set Python hash seed & model-specific seeds.
- Large dataset training may benefit from limiting `max_features` or sampling during prototyping.

## Troubleshooting
| Issue | Cause | Fix |
|-------|-------|-----|
| `FileNotFoundError: IMDB Dataset.csv` | Dataset not in root folder | Add file to project root. |
| `ValueError: Unable to infer columns` | Unexpected column names | Manually rename columns to `review` & `sentiment`. |
| Memory usage high | Large TF-IDF matrix | Reduce `max_features`, increase `min_df`, or sample data. |
| Slow training | Large feature set | Lower n-gram range to (1,1) or reduce feature cap. |

## License
Provide your chosen license (e.g., MIT) if you intend to share/distribute.

## Next Steps
- Integrate a web interface.
- Add automated tests for `clean_text` and inference.
- Log metrics & parameters with MLflow or Weights & Biases.

---
Feel free to extend or ask for a variant tailored to deployment, deep learning, or benchmarking.
