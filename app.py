
import streamlit as st, joblib, re, nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords'); nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
negations = {'not','no','never','none','nobody','nothing','neither','nor','cannot'}
stop_words = stop_words - negations
lemmatizer = WordNetLemmatizer()

contractions = {
    "don't": "do not", "didn't": "did not", "doesn't": "does not",
    "isn't": "is not", "can't": "can not", "won't": "will not",
    "i'm": "i am", "it's": "it is", "wasn't": "was not",
    "aren't": "are not", "couldn't": "could not", "shouldn't": "should not",
    "wouldn't": "would not", "haven't": "have not", "hasn't": "has not",
    "hadn't": "had not", "weren't": "were not", "ain't": "is not"
}
emoji_map = {
    '😡': ' angry ', '😠': ' angry ', '❤': ' love ', '😍': ' love ',
    '😂': ' laugh ', '😢': ' sad ', '😭': ' sad ', '👍': ' good ',
    '👎': ' bad ', '🔥': ' fire ', '💔': ' heartbroken ', '🙏': ' pray '
}

def clean_text(text):
    text = str(text).lower()
    for k, v in contractions.items(): text = text.replace(k, v)
    for e, w in emoji_map.items(): text = text.replace(e, w)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return ' '.join([lemmatizer.lemmatize(w) for w in text.split()
                     if w not in stop_words and len(w) > 1])

st.set_page_config(page_title="Entity Sentiment", page_icon="💬")
st.title("💬 Entity-Level Sentiment Analyzer")
st.write("Enter a brand/game/company and a comment — the model predicts sentiment.")

model = joblib.load('model.pkl')
tfidf = joblib.load('tfidf.pkl')

entity  = st.text_input("Entity (e.g. Borderlands, Amazon)")
comment = st.text_area("Comment")

if st.button("Predict"):
    text = entity + ' ' + clean_text(comment)
    pred = model.predict(tfidf.transform([text]))[0]
    st.success(f"**Predicted Sentiment:** {pred}")
