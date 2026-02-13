import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from model import insurancePredictionModel

DATASET_PATH = ".\\dataset.csv"
EDA_PATH = ".\\eda"
EVALUATION_FOLDER = ".\\eval_data"

def loadDataset():
    df = pd.read_csv(DATASET_PATH)

    print(df.head())
    print(df.info())
    
    return df

def getInsights(df):
    if not os.path.exists(EDA_PATH):
        os.mkdir(EDA_PATH)

    plt.figure(figsize=(10, 5))
    sns.histplot(df["charges"], kde=True, color="blue")
    plt.title("Insurance charges distribution")
    plt.savefig(os.path.join(EDA_PATH, "insurance_charges_distribution.png"))

    plt.figure(figsize=(10, 8))
    sns.boxplot(x="smoker", y="charges", data=df)
    plt.title("Smoker | Non smokers charges")
    plt.savefig(os.path.join(EDA_PATH, "smoker_charges.png"))

    corr_df = df.copy()
    corr_df["smoker"] = corr_df["smoker"].map({"yes":1, "no":0})
    corr_df["sex"] = corr_df["sex"].map({"male":1, "female":0})
    corr_df["region"] = corr_df["region"].map({"northwest":3,"northeast":2,"southwest":1, "southeast":0})
    plt.figure(figsize=(10,8))
    sns.heatmap(corr_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.savefig(os.path.join(EDA_PATH, "correlation_heatmap.png"))

    plt.figure(figsize=(10, 5))
    sns.scatterplot(x="bmi", y="charges", data=df)
    plt.title("BMI and charges")
    plt.savefig(os.path.join(EDA_PATH, "BMI_charges.png"))

    plt.figure(figsize=(10, 5))
    sns.scatterplot(x="bmi", y="charges", hue="smoker", data=df)
    plt.axvline(18.5, color="blue")
    plt.axvline(25, color="blue")
    plt.axvline(30, color="red")
    plt.axvline(35, color="blue")
    plt.axvline(40, color="blue")
    plt.title("BMI and charges (smokers and non smokers)")
    plt.savefig(os.path.join(EDA_PATH, "BMI_smokers_charges.png"))

def preprocessData(df):
    df["bmi_smoker"] = df["bmi"] * df["smoker"].map({"yes":1, "no":0})

    X = df[['age', 'bmi', 'children', 'smoker', 'bmi_smoker']]
    Y = np.log(df["charges"].values.reshape(-1, 1))

    numerical_columns = ["bmi", "age", "children", "bmi_smoker"]
    categorical_columns = ["smoker"]

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(drop="first"), categorical_columns)
    ])

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32)
    Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32)

    return X_train_tensor, Y_train_tensor, X_test_tensor, Y_test_tensor


def main():
    dataframe = loadDataset()
    getInsights(dataframe)

    x_train, y_train, x_test, y_test = preprocessData(dataframe)

    model = insurancePredictionModel(x_train.shape[1])
    criterion = nn.MSELoss()
    optimier = optim.Adam(model.parameters(), lr=0.05)

    epochs = 2500
    train_losses = []
    test_losses = []

    for epoch in range(epochs):
        model.train()
        y_pred = model(x_train)
        loss = criterion(y_pred, y_train)
        optimier.zero_grad()
        loss.backward()
        optimier.step()

        model.eval()
        with torch.no_grad():
            test_pred = model(x_test)
            test_loss = criterion(test_pred, y_test)
        
        train_losses.append(loss.item())
        test_losses.append(test_loss.item())

        if (epoch+1)%100 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Train loss:{loss.item():.4f} - Test loss: {test_loss.item():.4f}")
    
    if not os.path.exists(EVALUATION_FOLDER):
        os.mkdir(EVALUATION_FOLDER)

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train loss", color="red")
    plt.plot(test_loss, label="Test loss", color="blue")
    plt.title("Train vs Test Loss")
    plt.xlabel("epochs")
    plt.ylabel("loss")
    plt.legend()
    plt.savefig(os.path.join(EVALUATION_FOLDER, "train_test_loss.png"))

    model.eval()
    with torch.no_grad():
        log_preds = model(x_test)
    
    actual_values = np.exp(y_test)
    predicted_values = np.exp(log_preds)

    r2 = r2_score(actual_values, predicted_values)
    mae = mean_absolute_error(actual_values, predicted_values)

    print(f"R-squared Score: {r2:.4f}")
    print(f"Mean squared error: {mae:.2f}")

    plt.figure(figsize=(10,10))
    plt.scatter(actual_values, predicted_values, alpha=0.5, color="teal")
    plt.plot([actual_values.min(), actual_values.max()], [actual_values.min(), actual_values.max()], 'r--', lw=2)
    plt.xlabel("Actual charges")
    plt.ylabel("Predicted charges")
    plt.title("Actual vs Predicted values")
    plt.savefig(os.path.join(EVALUATION_FOLDER, "actual_predicted_values.png"))


if __name__ == "__main__":
    main()