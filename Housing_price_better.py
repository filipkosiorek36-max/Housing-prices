import pandas as pd
import numpy as np
import re
import kagglehub
import sklearn
import os
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
#Wymusznie pandas jako wyjscia
sklearn.set_config(transform_output= 'pandas')

#Pobranie danych
path = kagglehub.competition_download('home-data-for-ml-course')
print("Path to competition files:", path)

path_to_train = os.path.join(path, 'train.csv')
path_to_test = os.path.join(path, 'test.csv')

train_data = pd.read_csv(path_to_train)
test_data = pd.read_csv(path_to_test)

#Usuwanie anomali
train_data = train_data.drop(
    train_data[
        (train_data["GrLivArea"] > 4000) & (train_data['SalePrice'] < 300000)
    ].index
)

#Rozdzielenie danych
Y_train = np.log1p(train_data['SalePrice'])
Id_train = train_data['Id']
Id_test = test_data['Id']
X_train = train_data.drop(columns= ['SalePrice', 'Id'])
X_test = test_data.drop(columns= ['Id'])

#Przygotowanie do zmiany wartosci slownych na liczby
qual_map = {
    'Po' : 1,
    'Fa' : 2,
    'TA' : 3,
    'Gd' : 4,
    'Ex' : 5,
    'Na' : 0,
    'None' : 0,
}
qual_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC','KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC', ]

bsmnt_map = {
    'GLQ' : 6,
    'ALQ' : 5,
    'BLQ' : 4,
    'Rec' : 3,
    'LwQ' : 2,
    'Unf' : 1,
    'Na' : 0,
    'None' : 0,
}
bsmnt_cols = ['BsmtFinType1', 'BsmtFinType2']

maps = [(qual_cols, qual_map,), (bsmnt_cols, bsmnt_map)]

for cols , mapping in maps:
    for col in cols:
        for df in (X_train, X_test):
            if col not in df.columns:
                continue
            df[col] = df[col].map(mapping).fillna(0).astype(int)

for df in (X_train, X_test):
    if "MSSubClass" in df:
        df['MSSubClass'] = df['MSSubClass'].astype(str)
    df['TotalSF'] = df["TotalBsmtSF"].fillna(0) + df["2ndFlrSF"].fillna(0) + df["1stFlrSF"].fillna(0)
    df["TotalBath"] = (
    df["FullBath"].fillna(0)
      + 0.5 * df["HalfBath"].fillna(0)
      + df["BsmtFullBath"].fillna(0)
      + 0.5 * df["BsmtHalfBath"].fillna(0)
    )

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
cv = KFold(n_splits= 5 ,shuffle= True, random_state= 42)
#Pojedynczy model
model_xgb = XGBRegressor(**param_XGB, random_state = 42, n_jobs = -1)

#wyniki modelu
score_xgb = cross_val_score(model_xgb, X_train, Y_train, cv =cv, scoring = 'neg_root_mean_squared_error')
print(f'Wynik z XGB: {-score_xgb.mean():.4f} (+/- {score_xgb.std():.4f})')
#Modelu do poblikacji
model_xgb.fit(X_train, Y_train)

Y_test = model_xgb.predict(X_test)
Y_test = np.expm1(Y_test)

submission = pd.DataFrame({
    'Id': Id_test,
    'SalePrice': Y_test,
})

submission.to_csv('submission.csv', index = False)
