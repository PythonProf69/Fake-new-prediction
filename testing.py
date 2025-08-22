import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

print("Loading model and vectorizer...")
model = joblib.load('news_classifier_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')
print("Files loaded successfully.")

port_stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    stemmed_content = [port_stemmer.stem(word) for word in stemmed_content if word not in stop_words]
    stemmed_content = ' '.join(stemmed_content)
    return stemmed_content

if __name__ == '__main__':
    user_input = input("Enter the news text to check:\n\n")
    
    processed_input = stemming(user_input)
    vectorized_input = vectorizer.transform([processed_input])
    prediction = model.predict(vectorized_input)
    
    print("\n--- Prediction ---")
    if prediction[0] == 'FAKE':
        print("🚨 The model predicts that this news is FAKE.")
    else:
        print("✅ The model predicts that this news is REAL.")