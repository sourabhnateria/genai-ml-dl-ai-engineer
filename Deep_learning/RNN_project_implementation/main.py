import streamlit as st
from tensorflow.keras.models import load_model
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import os

# loading the tensorflow model for prediction
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = load_model(os.path.join(BASE_DIR, "model.h5"))

with open(os.path.join(BASE_DIR, "tokenizer.pkl"),'rb') as file:
    tokenizer=pickle.load(file)
    
st.title("Tweets sentiment analysis")

tweet=st.text_area('Enter the tweet: ' , placeholder='{for better accuracy you must include good, bad like words}')

if st.button('Predict Sentiment') and tweet.strip():
    sequences=tokenizer.texts_to_sequences([tweet])
    sequences=pad_sequences(sequences, padding='post',maxlen=99)
    
    prediction=model.predict(sequences)
    predicted_class=np.argmax(prediction,axis=1)[0]
    
    
    sentiment_map={0:'Negative',1:'Neutral',2:'Positive'}
    
    st.write("Sentiment", sentiment_map[predicted_class])