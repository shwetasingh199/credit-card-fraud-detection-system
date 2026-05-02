from sklearn.preprocessing import StandardScaler

def preprocess(X_train, X_test):

    scaler = StandardScaler()

    X_train["Amount_Scaled"] = scaler.fit_transform(X_train[["Amount"]])
    X_test["Amount_Scaled"] = scaler.transform(X_test[["Amount"]])

    X_train = X_train.drop("Amount", axis=1)
    X_test = X_test.drop("Amount", axis=1)

    return X_train, X_test, scaler