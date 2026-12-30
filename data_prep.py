from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# Shared configuration for all models
RANDOM_STATE = 42
TEST_SIZE = 0.2

DATA_PATH = Path(__file__).resolve().parent / "data" / "online_shoppers_intention.csv"

CATEGORICAL_FEATURES = [
    "Month",
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType"
]

NUMERICAL_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay"
]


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

def create_preprocessor(scale=False):

    # The scaling is optional depending on the model
    numerical_transformer = StandardScaler() if scale else "passthrough"

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ), CATEGORICAL_FEATURES),

            ("numerical", numerical_transformer,
             NUMERICAL_FEATURES)
        ],
        remainder="passthrough"
    )

    return preprocessor

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_split()

    print("Training set:", X_train.shape)
    print("Test set:", X_test.shape)

    print("Training class distribution:")
    print(y_train.value_counts(normalize=True))

    print("Test class distribution:")
    print(y_test.value_counts(normalize=True))

    preprocessor = create_preprocessor()
    X_train_encoded = preprocessor.fit_transform(X_train)

    print("Original training shape:", X_train.shape)
    print("Encoded training shape:", X_train_encoded.shape)

    scaled_preprocessor = create_preprocessor(scale=True)
    X_train_scaled = scaled_preprocessor.fit_transform(X_train)
    numerical_slice = scaled_preprocessor.output_indices_["numerical"]

    print("Scaled training shape:", X_train_scaled.shape)
    print("Output type:", type(X_train_scaled))

    print("Numerical means:",
        X_train_scaled[:, numerical_slice].mean(axis=0))

    print("Numerical standard deviations:",
        X_train_scaled[:, numerical_slice].std(axis=0))