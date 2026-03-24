import streamlit as st
import pickle
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import string
from nltk.stem import PorterStemmer

try:
    tdif = pickle.load(open('model/vectorizer.pkl', 'rb'))
    model = pickle.load(open('model/mnb_model.pkl', 'rb'))
except Exception as e:
    st.error(f"Error while loading the file, {e}")

st.header(":red[SMS SPAM DETECTION]")
label_text = ("<p style = 'font-size: 30px; margin-bottom: 2px'>"
              "Enter the message"
              "</p>")
st.markdown(label_text, unsafe_allow_html=True)
user_text = st.text_area(label='hidden', label_visibility='hidden', height=200)

stop_words = set(stopwords.words("english"))
porter_stem = PorterStemmer()

def word_processing(sentence: str) -> str:
    words = word_tokenize(sentence)
    words_list =[]

    for word in words:
        if word.isalnum() and len(word) > 2 and word not in stop_words and word not in string.punctuation:
            words_list.append(porter_stem.stem(word))

    return " ".join(words_list)

if st.button("Predict", width=150):
    if user_text:
        transformed_text = word_processing(user_text)
        vector_input = tdif.transform([transformed_text])
        predict_value = model.predict(vector_input)[0]

        if predict_value == 1:
            st.error("Spam")
        else:
            st.success("Not Spam")
    else:
        st.error("Please provide the message")