import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATASET_PATH = ".\\dataset.csv"
EDA_PATH = ".\\eda"

def loadDataset():
    df = pd.read_csv(DATASET_PATH)

    #print(df.head())
    #print(df.info())
    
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
    plt.axvline(30, color="red") #obesity
    plt.axvline(35, color="blue")
    plt.axvline(40, color="blue")
    plt.title("BMI and charges (smokers and non smokers)")
    plt.savefig(os.path.join(EDA_PATH, "BMI_smokers_charges.png"))

def main():
    dataframe = loadDataset()
    getInsights(dataframe)

if __name__ == "__main__":
    main()