import pickle
import re
import string
from flask import Flask, render_template, request

# CREATE FLASK APP
app = Flask(__name__)

# Text cleaning function (same as training)
def clean_text(text):

    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()

    return text


# Load model and vectorizer

model = pickle.load(open("model\\spam_model.pkl", "rb"))
vectorizer = pickle.load(open("model\\vectorizer.pkl", "rb"))


@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    probability = ""

    if request.method == "POST":

        email = request.form["email"]
        email = clean_text(email)

        vector = vectorizer.transform([email])

        prediction = model.predict(vector)[0]
        prob = model.predict_proba(vector)[0][1]

        if prediction == 1:
            result = "SPAM"
        else:
            result = "NOT SPAM"

        probability = str(round(prob * 100, 2)) + "%"

    return render_template("index.html", result=result, probability=probability)


if __name__ == "__main__":
    app.run(debug=True)