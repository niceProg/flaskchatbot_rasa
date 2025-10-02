import nltk
import numpy as np
from nltk.stem.porter import PorterStemmer
import string

# Inisialisasi stemmer
stemmer = PorterStemmer()

# Tokenisasi kalimat
def tokenize(sentence):
    return nltk.word_tokenize(sentence)

# Stem kata (ubah ke bentuk dasar)
def stem(word):
    return stemmer.stem(word.lower())

# Buat vektor bag of words
def bag_of_words(tokenized_sentence, all_words):
    # Stem setiap kata di kalimat
    sentence_words = [stem(w) for w in tokenized_sentence]

    # Buat vektor
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, w in enumerate(all_words):
        if w in sentence_words:
            bag[idx] = 1.0

    return bag
