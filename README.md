# Spam_Project
# SMS Spam Detector

A machine learning web app that reads a text message and classifies it as **spam** or **ham** (legitimate). Built as a full pipeline: data cleaning, training, evaluation, tuning, saving the model and public deployment.

**Live app:** https://spamproject-hfzphis3x9azwfc9dltlss.streamlit.app/

> The free hosting puts apps to sleep when idle. If you see a "wake up" button, click it and wait a few seconds.

## Features

- Paste any SMS and get a prediction with a confidence percentage
- TF-IDF text features with a Naive Bayes / Logistic Regression comparison
- Hyperparameter tuning with GridSearchCV
- Deployed on Streamlit Community Cloud

## Dataset

Kaggle's [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) (`spam.csv`), about 5,500 labelled English messages. The classes are imbalanced (far more ham than spam), so precision, recall and F1 are used instead of accuracy alone.

## Project structure

```
spam_project/
├── app.py                  # Streamlit web app
├── requirements.txt        # Dependencies for deployment
├── models/
│   └── spam_model.joblib   # Trained pipeline (TF-IDF + classifier)
├── data/
│   └── spam.csv            # Dataset
└── notebook.ipynb          # Training and evaluation
```

## Method

1. **Clean:** keep label and text, map ham = 0 and spam = 1, remove duplicates
2. **Split:** 80% train / 20% test, stratified, `random_state=42`
3. **Features:** TF-IDF (lowercase, English stop words removed)
4. **Models:** Multinomial Naive Bayes and Logistic Regression
5. **Tune:** GridSearchCV (5-fold) over n-gram range and Naive Bayes alpha
6. **Save:** the best pipeline is saved with joblib

## Results

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---|---|---|---|
| Naive Bayes | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Logistic Regression | _fill in_ | _fill in_ | _fill in_ | _fill in_ |
| Tuned model | _fill in_ | _fill in_ | _fill in_ | _fill in_ |

Best parameters: _fill in_

## Run locally

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

## Retrain the model

Open `notebook.ipynb`, run all cells, and the model is saved to `models/spam_model.joblib`.

## Limitations

- English only; it does not understand Swahili or Sheng
- Trained on a small, older dataset, so new spam styles may be missed
- Word-based features can be fooled by disguised spelling (for example `fr33 m0ney`)

## Future work

- Add local-language (Swahili and Sheng) messages and retrain
- Try SVM or transformer models such as BERT
- Tune the probability threshold
- Add a user feedback button to collect corrections

## Author

Peter Robi · Computer Science
## License

For educational use.
