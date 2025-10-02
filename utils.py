import nltk
import numpy as np
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import string

# Download tokenizer & stopword saat pertama kali
nltk.download('punkt')

# Factory stemmer Bahasa Indonesia
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Stopwords Bahasa Indonesia dasar (bisa dikembangkan)
stopwords_id = set([
    "yang", "dari", "di", "ke", "dan", "atau", "saya", "kamu", "ada",
    "itu", "ini", "dengan", "untuk", "pada", "apa", "ya", "tidak", "kalau",
    "jadi", "bagaimana", "berapa"
])

def tokenize(text):
    return nltk.word_tokenize(text)

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = tokenize(text)
    tokens = [stemmer.stem(w) for w in tokens if w not in stopwords_id]
    return tokens

def bag_of_words(tokenized_sentence, all_words):
    tokenized_sentence = [stemmer.stem(w) for w in tokenized_sentence]
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, w in enumerate(all_words):
        if w in tokenized_sentence:
            bag[idx] = 1.0
    return bag
