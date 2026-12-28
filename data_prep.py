import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Shared configuration for all models
RANDOM_STATE = 42
TEST_SIZE = 0.2

DATA_PATH = Path(__file__).resolve().parent / "data" / "online_shoppers_intention.csv"


def load_data():
    df = pd.read_csv(DATA_PATH)

    # Convert Boolean columns to binary values
    df["Revenue"] = df["Revenue"].astype(int)
    df["Weekend"] = df["Weekend"].astype(int)

    return df


def load_split():
    df = load_data()

    # Separate input features and target variable
    X = df.drop(columns=["Revenue"])
    y = df["Revenue"]

    # Stratification preserves the class distribution
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_split()

    print("Training set:", X_train.shape)
    print("Test set:", X_test.shape)

    print("Training class distribution:")
    print(y_train.value_counts(normalize=True))

    print("Test class distribution:")
    print(y_test.value_counts(normalize=True))