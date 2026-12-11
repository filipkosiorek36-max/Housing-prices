import pandas as pd
import numpy as np
import kagglehub
import sklearn
import os
from sklearn.preprocessing import OneHotEncoder

#Wymusznie pandas jako wyjscia
sklearn.set_config(transform_output= 'pandas')

#Pobranie danych
path = kagglehub.competition_download('home-data-for-ml-course')
print("Path to competition files:", path)

path_to_train = os.path.join(path, 'train.csv')
path_to_test = os.path.join(path, 'test.csv')

train_data = pd.read_csv(path_to_train)
test_data = pd.read_csv(path_to_test)

#Rozdzielenie danych
Y_train = np.log1p(train_data['SalePrice'])
Id_train = train_data['Id']
Id_test = test_data['Id']
X_train = train_data.drop(columns= ['SalePrice', 'Id'])
X_test = test_data.drop(columns= ['Id'])

#Przygotowaanie danych do modelu
X_train_numb = X_train.select_dtypes(include= ['number'])
X_test_numb = X_test.select_dtypes(include = ['number'])

X_train_word = X_train.select_dtypes(include = ['object', 'category', 'str'])
X_test_word = X_test.select_dtypes(include = ['object', 'category', 'str'])

#usuwanie brakow slow i zmiana na liczby
X_train_word = X_train_word.fillna('None')
X_test_word = X_test_word.fillna('None')

encoder = OneHotEncoder(handle_unknown = 'ignore', sparse_output = False)
X_train_word = encoder.fit_transform(X_train_word)
X_test_word = encoder.transform(X_test_word)

#Polaczenie kolumn
X_train = pd.concat([X_train_numb, X_train_word], axis = 1)
X_test = pd.concat([X_test_numb, X_test_word], axis = 1)