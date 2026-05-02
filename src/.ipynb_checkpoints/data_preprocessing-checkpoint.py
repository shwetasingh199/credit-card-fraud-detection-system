import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def basic_info(df):
    print("Shape:", df.shape)
    print("\nColumns:\n", df.columns)
    print("\nClass Distribution:\n", df['Class'].value_counts())
    print("\nMissing Values:\n", df.isnull().sum())

def preprocess_data(df):
    df = df.copy()

    # Keep amount for scaling later
    df['Amount_Scaled'] = df['Amount']

    # Drop unused columns
    df.drop(['Amount', 'Time'], axis=1, inplace=True)

    return df