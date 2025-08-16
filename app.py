from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

with open('label_encoder.pkl', 'rb') as le_file:
    label_encoder = pickle.load(le_file)

def safe_transform(label_encoder, label):
    try:
        return label_encoder.transform([label])[0]
    except ValueError:
        # If the label is unseen, return a default value like -1 or another appropriate label
        return -1  # or 'unknown'

def get_clean_data(form_data):
    women_age = int(form_data["women's age"])
    men_age = int(form_data["men's age"])
    family_type = (form_data["family type"])
    girl_job = (form_data["girl's job"])
    boy_job = (form_data["boy's job"])
    marry_condition = (form_data["marry condition"])
    women_married_unmarried = (form_data["women married/unmarried"])

    cleaned_data = {
        "women's age":[women_age],
        "men's age":[men_age],
        "family type":[family_type],
        "girl's job":[girl_job],
        "boy's job":[boy_job],
        "marry condition":[marry_condition],
        "women married/unmarried":[women_married_unmarried]
    }
    return cleaned_data


@app.route('/',methods=['GET'])
def home():
    return render_template("index.html")

@app.route("/predict", methods=['POST'])
def get_prediction():
    data = request.form
    clean_data = get_clean_data(data)
    data_df = pd.DataFrame(clean_data)

    # Safe transformation of categorical columns
    data_df['family type'] = [safe_transform(label_encoder, val) for val in data_df['family type']]
    data_df["girl's job"] = [safe_transform(label_encoder, val) for val in data_df['girl\'s job']]
    data_df["boy's job"] = [safe_transform(label_encoder, val) for val in data_df['boy\'s job']]
    data_df['marry condition'] = [safe_transform(label_encoder, val) for val in data_df['marry condition']]
    data_df['women married/unmarried'] = [safe_transform(label_encoder, val) for val in data_df['women married/unmarried']]

    # Load model
    with open("model.pkl", 'rb') as obj:
        model = pickle.load(obj)

    prediction = model.predict(data_df)
    prediction = round(float(prediction), 2)

    response = {"Prediction": prediction}
    return render_template("index.html", prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)