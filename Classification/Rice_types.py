import sklearn
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import matplotlib as plt
import kagglehub

#not doing specific imports to grasp better each function, will redo later optimally


def main():
    # Download latest version
    path = kagglehub.dataset_download("mssmartypants/rice-type-classification")

    # Hardware setup
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())
    print("Current device:", torch.cuda.current_device() if torch.cuda.is_available() else "CPU only")
    print("Device name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Preprocess + normalization
    data = pd.read_csv(
        r"C:\Users\erice\OneDrive\Área de Trabalho\rice-type-classification\versions\2\riceClassification.csv")
    data.dropna(inplace=True)
    data.drop(["id"], axis=1, inplace=True)
    original_df = data.copy()
    for column in data:
        data[column]= data[column]/data[column].abs().max()

    # Explorative analysis
    print("Unique classes:", data["Class"].unique())
    print("Class distribution:\n", data["Class"].value_counts())

    #array setup
    x = np.array(data.iloc[:,:-1])
    y = np.array(data.iloc[:, -1])
    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x, y, test_size=0.3)
    x_test, x_val, y_test, y_val = sklearn.model_selection.train_test_split(x_test, y_test, test_size=0.5)
    #test with .shape

    #pytorch object into tensor
    class dataset(torch.utils.data.DataLoader):
        def __init__(self,x,y):
            self.x = torch.tensor(x,dtype = torch.float32).to(device)
            self.y = torch.tensor(y,dtype = torch.float32).to(device)
        def __len__(self):
            return len(self.x)

        def __getitem__(self, index):
            return self.x[index],self.y[index]

    training_data = dataset(x_train,y_train)
    validation_data = dataset(x_val,y_val)
    testing_data = dataset(x_test,y_test)

    #DataLoaders
    train_dataloader = torch.utils.data.DataLoader(training_data, batch_size=7,shuffle=True)
    validation_dataloader = torch.utils.data.DataLoader(validation_data, batch_size=7, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(testing_data, batch_size=7, shuffle=True)

    #model


if __name__ == "__main__":
    main()
