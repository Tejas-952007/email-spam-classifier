import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

# Download necessary NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# Load the vectorizer and model
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# Page Configuration
st.set_page_config(page_title="Email Spam Classifier", page_icon="📧", layout="centered")

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stTextArea textarea {
        border-radius: 10px;
        border: 2px solid #4a90e2;
        font-size: 16px;
    }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        background-color: #4a90e2;
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 10px;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #357abd;
        border: none;
        color: white;
    }
    .header-text {
        text-align: center;
        color: #1e3d59;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    .result-box {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
        font-size: 24px;
        font-weight: bold;
    }
    .spam {
        background-color: #ffe6e6;
        color: #cc0000;
        border: 2px solid #cc0000;
    }
    .not-spam {
        background-color: #e6fffa;
        color: #008767;
        border: 2px solid #008767;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='header-text'>📧 Email/SMS Spam Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #555;'>Detect if your message is Spam or Ham using Machine Learning</p>", unsafe_allow_html=True)

input_sms = st.text_area("Enter the message", placeholder="Type your email or SMS here...", height=150)

if st.button('Predict'):
    if not input_sms.strip():
        st.warning("Please enter some text to classify.")
    else:
        # 1. Preprocess
        transformed_sms = transform_text(input_sms)
        
        # 2. Vectorize
        vector_input = tfidf.transform([transformed_sms])
        
        # 3. Predict
        result = model.predict(vector_input)[0]
        
        # 4. Display
        if result == 1:
            st.markdown("<div class='result-box spam'>🚨 SPAM DETECTED</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='result-box not-spam'>✅ NOT SPAM</div>", unsafe_allow_html=True)

st.sidebar.title("About")
st.sidebar.info(
    "This application uses a Multinomial Naive Bayes classifier trained on the SMS Spam Collection dataset. "
    "It processes text by lowercasing, tokenizing, removing stopwords/punctuation, and stemming."
)
st.sidebar.markdown("---")
st.sidebar.write("Developed with ❤️ by Antigravity")
