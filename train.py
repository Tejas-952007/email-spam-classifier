import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
import os
import kagglehub

# Download NLTK resources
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

# 1. Download the dataset
print("Downloading dataset...")
path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
csv_path = os.path.join(path, 'spam.csv')

# 2. Load data
print("Loading data...")
df = pd.read_csv(csv_path, encoding='latin-1')

# 3. Data Cleaning
df.drop(columns=['Unnamed: 2','Unnamed: 3','Unnamed: 4'], inplace=True)
df.rename(columns={'v1':'target','v2':'text'}, inplace=True)

encoder = LabelEncoder()
df['target'] = encoder.fit_transform(df['target'])

df.drop_duplicates(keep='first', inplace=True)

# 4. Preprocessing
print("Preprocessing text...")
df['transformed_text'] = df['text'].apply(transform_text)

# 5. Model Training
print("Training model...")
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['transformed_text']).toarray()
y = df['target'].values

mnb = MultinomialNB()
mnb.fit(X, y)

# 6. Save models
print("Saving models...")
pickle.dump(tfidf, open('vectorizer.pkl', 'wb'))
pickle.dump(mnb, open('model.pkl', 'wb'))

print("Training completed successfully!")
