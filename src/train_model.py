import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
def clean_features(df):
    df = df.drop(["Time"], axis=1)
    return df
def train_model(df):
    X = df.drop('Class', axis=1)
    y = df['Class']

    # ✅ SCALE HERE
    scaler = StandardScaler()
    X['Amount_Scaled'] = scaler.fit_transform(X[['Amount_Scaled']])

    # ✅ Ensure models folder exists
    os.makedirs("models", exist_ok=True)

    # ✅ Save scaler
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved ✅")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print("Before SMOTE:\n", y_train.value_counts())
    print("After SMOTE:\n", y_train_res.value_counts())

    # Model
    from sklearn.ensemble import RandomForestClassifier

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("Training model...")
    model.fit(X_train_res, y_train_res)

    # ✅ Save model properly
    joblib.dump(model, "models/fraud_model.pkl")
    print("Model saved successfully ✅")

    return model, X_test, y_test