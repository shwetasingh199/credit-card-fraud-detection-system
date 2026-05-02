from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

def train_model(X_train, y_train):

    # 🔥 STEP 1: Reduce dataset size (FAST + SMART)
    rus = RandomUnderSampler(random_state=42)
    X_res, y_res = rus.fit_resample(X_train, y_train)

    # 🔥 STEP 2: SMOTE but only on reduced data
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_res, y_res)

    # 🔥 STEP 3: FAST MODEL (optimized)
    model = RandomForestClassifier(
        n_estimators=80,      # reduced from 300
        max_depth=12,         # prevents heavy computation
        n_jobs=-1,            # uses all CPU cores
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_res, y_res)

    return model