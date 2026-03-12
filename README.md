## Subreddit Post Sentiment Classification

This project explores **sentiment classification of Reddit posts** using classical NLP and machine learning techniques in a Jupyter notebook (`psc.ipynb`).  
It loads labeled Reddit data, performs text preprocessing (tokenization, stop-word removal, lemmatization), extracts features (bag-of-words / TF‑IDF, lexicon-based scores), and trains several classifiers (e.g. Logistic Regression, SVM, neural networks). Evaluation is performed on separate validation and test sets.

### Project Structure

- **`psc.ipynb`**: Main Jupyter notebook containing all code:
  - Installing / importing dependencies
  - Loading training, validation, and test datasets
  - Text preprocessing with `spaCy` and `nltk`
  - Feature extraction with `CountVectorizer` and `TfidfVectorizer`
  - Model training and hyperparameter search (Logistic Regression, SVM, MLP, etc.)
  - Evaluation metrics, tables, and plots

### Data

The notebook loads JSON datasets directly from GitHub:

- Train: `https://raw.githubusercontent.com/rpsoft/tad_course/main/reddit_sentiment_train.json`
- Validation: `https://raw.githubusercontent.com/rpsoft/tad_course/main/reddit_sentiment_validation.json`
- Test: `https://raw.githubusercontent.com/rpsoft/tad_course/main/reddit_sentiment_test.json`

Each example contains:

- Reddit post text
- Sentiment label (e.g. `negative`, `neutral`, `positive`, `very positive`, `very negative`)

The notebook maps these labels to numeric classes for modeling.

### Requirements

You will need:

- **Python 3.8+**
- Jupyter (Notebook or Lab)

The notebook itself installs some libraries via `pip`, but having them pre-installed is convenient. Core dependencies include:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `nltk`
- `spacy`
- `vaderSentiment`
- `prettytable`

You can install commonly used packages with:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk spacy vaderSentiment prettytable
python -m spacy download en_core_web_sm
```

> Note: The notebook currently calls `spacy.load('en')`. If needed, update it to `spacy.load('en_core_web_sm')` locally.

### How to Run

1. **Clone or download** this repository / folder.
2. (Optional but recommended) **Create and activate a virtual environment**:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # on macOS / Linux
   # .venv\Scripts\activate   # on Windows
   ```

3. **Install dependencies** (see the section above).
4. **Launch Jupyter** in this directory:

   ```bash
   jupyter notebook
   ```

5. Open `psc.ipynb` and **run the cells in order**:
   - First cells install / import libraries.
   - Then data is loaded and preprocessed.
   - Models are trained and evaluated; metrics and plots will be displayed inside the notebook.

### Output and Evaluation

The notebook reports multiple metrics to compare models, such as:

- Accuracy, precision, recall, F\(_1\), F\(_\beta\)
- Confusion matrices
- PrettyTable summaries of model performance
- Label distribution plots and other visualizations

These outputs help analyze which modeling choices and feature representations work best for Reddit sentiment classification.

### Reproducibility Notes

- Because the data is fetched from remote URLs, you will need an **active internet connection** to run the notebook as‑is.
- Some models use random initialization; for fully reproducible runs, you may wish to set `random_state` on scikit‑learn estimators and any relevant split functions.

### Extending the Project

Ideas for further work:

- Add more advanced text features (e.g. n‑grams, character-level features).
- Try modern models such as **transformers** (e.g. BERT) using `transformers`/`torch`.
- Experiment with class rebalancing, threshold tuning, or cost‑sensitive learning.
- Package the best model into a small API or CLI that predicts sentiment for new Reddit posts.

