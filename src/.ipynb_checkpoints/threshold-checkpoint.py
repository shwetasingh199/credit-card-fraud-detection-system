import numpy as np

def find_best_threshold(model, X_test, y_test):

    probs = model.predict_proba(X_test)[:, 1]

    best_t = 0.5
    best_score = 0

    for t in np.arange(0.1, 0.9, 0.05):

        preds = (probs > t).astype(int)

        score = ((preds == y_test).sum()) / len(y_test)

        if score > best_score:
            best_score = score
            best_t = t

    return best_t