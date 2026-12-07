import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model=load_model(os.path.join(BASE_DIR,'nextword_model.h5'))


with open(os.path.join(BASE_DIR,'tokenizer.pkl'),'rb') as f:
    tokenizer=pickle.load(f)

reverse_index={idx:word for word,idx in tokenizer.word_index.items()}


max_len=44

def generate_text(seed_text,num_words=10):
    text=seed_text
    for _ in range(num_words):
        seq=tokenizer.texts_to_sequences([text])[0]
        padded=pad_sequences([seq],maxlen=max_len,padding='pre')
        preds=model.predict(padded,verbose=0)
        pos=np.argmax(preds)
        next_word= reverse_index.get(pos," ")
        text+=" "+ next_word
    return text
    
st.title('Next word pridiction with deep learning')

seed=st.text_input('Enter a Starting Text: ', 'Hello')

num_words=st.slider('Number of words to generate',1,20,10)

if st.button('Generate'):
    result=generate_text(seed,num_words)
    st.write(result)
    
