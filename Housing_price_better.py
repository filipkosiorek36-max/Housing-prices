import pandas as pd
import numpy as np
import re
import kagglehub
import sklearn
import os
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV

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

#czyszczenie kolumn przed lightgbm z nie prawdilowych znakow
X_train.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', col) for col in X_train.columns]
X_test.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', col) for col in X_test.columns]

#Parametry modeli 
param_XGB = {'n_estimators': 842, 'learning_rate': 0.0421655908098752, 'subsample': 0.6209362312304115, 'max_depth': 3, 'colsample_bytree': 0.5578709380179304}
param_LGBM = {'n_estimators': 733, 'learning_rate': 0.02601164173888518, 'num_leaves': 30, 'max_depth': 5, 'feature_fraction': 0.3585803057956904, 'min_data_in_leaf': 21}

# Finalne modele
model_xgb = XGBRegressor(**param_XGB, random_state = 42, n_jobs = -1)
model_lgb = LGBMRegressor(**param_LGBM, random_state = 42, n_jobs = -1, verbose = -1)

# Laczenie modeli
stack_model = StackingRegressor(
    estimators = [('xgb', model_xgb), ('lgb', model_lgb)],
    final_estimator = RidgeCV(alphas = np.logspace(-3, 3 ,100)),
    cv = 5,
    n_jobs = -1,
)

stack_scores = cross_val_score(
    stack_model, X_train, Y_train, scoring = 'neg_root_mean_squared_error'
)

#Pojedyncze modele
score_xgb = cross_val_score(model_xgb, X_train, Y_train, scoring = 'neg_root_mean_squared_error')
score_lgb = cross_val_score(model_lgb, X_train, Y_train, scoring = 'neg_root_mean_squared_error')

print(f'Wynik z XGB: {-score_xgb.mean():.4f} (+/- {score_xgb.std():.4f}')
print(f'Wynik z XGB: {-score_lgb.mean():.4f}  (+/- {score_lgb.std():.4f}')

#wyniki laczenia
print(f'\nWyniki Całego modelu: {-stack_scores.mean():.4f} (+/- {stack_scores.std():.4f})')

