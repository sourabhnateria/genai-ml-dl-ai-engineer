import streamlit as st
import pandas as pd

st.write("My first app")

st.title("Hello Streamlit")

st.write("This is my first stramlit app")

st.header("Welcome to Streamlit")

st.subheader("This is a subheader")

st.text("This is plain text")


# Buttons, checkbox, radio buttons and sliders

if st.button("Click me!"):
    st.write("You clicked me!")
agree=st.checkbox("I agree")
if agree:
    st.write("you agreed")

level=st.slider("Select a Level", 1,10,5)
st.write(f"You selected {level}")

uploaded_file=st.file_uploader("Upload your file",type=["csv","txt","pdf"])

if uploaded_file is not None:
    df=pd.read_csv(uploaded_file)
    st.write(df.head())