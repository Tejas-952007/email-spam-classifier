# 📧 Email/SMS Spam Classifier

### 🌐 Live Website: [smart-spam-detector.streamlit.app](https://smart-spam-detector.streamlit.app/)

A machine learning-powered web application that classifies messages as **Spam** or **Ham** (Not Spam). This project uses a **Multinomial Naive Bayes** model with TF-IDF vectorization.

## 🚀 Features
- **Modern UI**: Built with Streamlit for a clean and interactive user experience.
- **Efficient Processing**: Implements text preprocessing (tokenization, stopword removal, stemming).
- **Real-time Prediction**: Instantly classifies entered text.

## 🛠️ Tech Stack
- **Frontend**: Streamlit
- **Machine Learning**: Scikit-Learn
- **Natural Language Processing**: NLTK
- **Data Handling**: Pandas, Numpy

## 📥 Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd email-spam
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   streamlit run app.py
   ```

## 🧠 Model Training
If you want to retrain the model:
```bash
python3 train.py
```
This will download the dataset and regenerate `model.pkl` and `vectorizer.pkl`.

## 📜 Dataset
The model is trained on the [UCI SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).


