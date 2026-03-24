# 📩 SMS Spam Detection

A machine learning project that classifies SMS messages as **Spam** or **Not Spam** using Natural Language Processing (NLP) techniques and a Multinomial Naive Bayes classifier, served through an interactive **Streamlit** web app.

---

## 📁 Project Structure

```
sms-spam-detection/
│
├── data/
│   └── spam.csv                  # Raw dataset (latin-1 encoded)
│   └── final_data.csv            # Cleaned & preprocessed dataset
│
├── model/
│   ├── vectorizer.pkl            # Saved TF-IDF vectorizer
│   └── mnb_model.pkl             # Saved Multinomial Naive Bayes model
│
├── notebook
│    └──cleaning_data.ipynb           # Data cleaning & preprocessing notebook
│    └──eda.ipynb                     # EDA, feature engineering & model training notebook
│
├── main.py                       # Streamlit web application
└── requirement.txt               # Python dependencies
```

---

## 🔄 Workflow

### 1. Data Cleaning (`cleaning_data.ipynb`)
- Loads the raw `spam.csv` dataset (Latin-1 encoding)
- Drops empty/null columns and removes duplicate rows
- Renames columns: `v1` → `target`, `v2` → `text`
- Encodes the target label using `LabelEncoder` (ham = 0, spam = 1)
- Saves the cleaned data to `final_data.csv`

### 2. Exploratory Data Analysis & Model Training (`eda.ipynb`)
- **EDA**: Class distribution (count plot, pie chart), and feature distributions
- **Feature Engineering**: Extracts three new features per message:
  - `no_of_char` — character count
  - `no_of_word` — word count
  - `no_of_sentence` — sentence count
- **Text Preprocessing**: Tokenization, stopword removal, stemming (Porter Stemmer), and punctuation filtering
- **Word Clouds**: Visualizes most frequent words for spam vs. ham messages
- **Model Training**: Compares three Naive Bayes variants:
  | Model | Notes |
  |---|---|
  | GaussianNB | Baseline |
  | **MultinomialNB** | ✅ Selected ( the best precision) |
  | BernoulliNB | Compared |
- **Vectorization**: TF-IDF with `max_features=3000`
- **Serialization**: Saves the TF-IDF vectorizer and the best model as `.pkl` files

### 3. Web Application (`main.py`)
- Built with **Streamlit**
- User inputs an SMS message in a text area
- The message is preprocessed (tokenization → stopword removal → stemming)
- Vectorized using the saved TF-IDF vectorizer
- Prediction is made using the saved Multinomial Naive Bayes model
- Result is displayed as **Spam** 🔴 or **Not Spam** 🟢

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/sms-spam-detection.git
   cd sms-spam-detection
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirement.txt
   ```

3. **Download NLTK data** (only needed once)
   ```python
   import nltk
   # nltk.download('stopwords')
   ```

4. **Run the notebooks in order**
   - `cleaning_data.ipynb` — cleans raw data
   - `eda.ipynb` — trains and saves the model

5. **Launch the Streamlit app**
   ```bash
   streamlit run main.py
   ```

---

## 📦 Dependencies

| Package      | Purpose                                 |
|--------------|-----------------------------------------|
| `pandas`     | Data manipulation                       |
| `numpy`      | Numerical operations                    |
| `matplotlib` | Plotting                                |
| `seaborn`    | Statistical visualization               |
| `nltk`       | NLP (tokenization, stopwords, stemming) |
| `wordcloud`  | Word cloud visualizations               |
| `sklearn`    | ML models, TF-IDF, label encoding       |
| `streamlit`  | Web application UI                      |

---

## 🧠 Model Performance

Three Naive Bayes variants were evaluated on an 80/20 train-test split. **MultinomialNB** was selected for deployment based on its superior precision score, which minimizes false positives (legitimate messages flagged as spam).

---

## 📊 Dataset

The raw dataset is `spam.csv`, a publicly available SMS spam collection dataset encoded in `latin-1`. It contains two columns:
- `v1` — label (`ham` or `spam`)
- `v2` — SMS message text

---

## 🖥️ App Preview

Enter any SMS message into the text box and click **Predict** to instantly classify it as Spam or Not Spam.
![image alt](preview/spam.png)
![image alt](preview/not-spam.png)
---

## 📄 License

This project is for educational purposes.
