import numpy as np
from sklearn.linear_model import LogisticRegression

def train_risk_model(stress):

    avg_stress = np.mean(stress)
    max_stress = np.max(stress)

    X = np.array([[avg_stress, max_stress]])

    X_train = np.array([
        [1e5, 2e5],
        [5e6, 7e6],
        [1e7, 2e7]
    ])

    y_train = np.array([0, 1, 1])

    model = LogisticRegression()
    model.fit(X_train, y_train)

    prediction = model.predict(X)

    if prediction[0] == 0:
        print("Structure is SAFE")
    else:
        print("Structure is AT RISK")

    return prediction