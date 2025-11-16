import joblib
import numpy as np

# load model using joblib (NOT pickle and NOT rb manual open)
model = joblib.load("popularity_model.pkl")

def predict(features_dict):
    """
    features_dict must contain:
    'duration_ms', 'loudness', 'tempo', 'energy', 'acousticness',
    'instrumentalness', 'danceability', 'valence'
    """

    # convert dict -> 2D array for sklearn
    X = np.array([[features_dict[col] for col in [
        'duration_ms',
        'loudness',
        'tempo',
        'energy',
        'acousticness',
        'instrumentalness',
        'danceability',
        'valence'
    ]]])

    prediction = model.predict(X)[0]   # numeric popularity 0–100

    # convert this to percentage of becoming hit (just scale)
    # we can treat popularity score as probability % directly
    probability_percent = prediction

    return probability_percent
