from sklearn.metrics import classification_report, precision_recall_curve, auc
import matplotlib.pyplot as plt

def evaluate(model, X_test, y_test):

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs > 0.35).astype(int)

    print(classification_report(y_test, preds))

    p, r, _ = precision_recall_curve(y_test, probs)
    auc_score = auc(r, p)

    print("PR-AUC:", auc_score)

    plt.plot(r, p)
    plt.title("Precision-Recall Curve")
    plt.savefig("outputs/pr_curve.png")
    plt.close()