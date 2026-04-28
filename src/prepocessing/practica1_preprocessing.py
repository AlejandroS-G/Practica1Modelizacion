import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler
from feature_engine.encoding import CountFrequencyEncoder

class Practica1Preprocess(BaseEstimator, TransformerMixin):
    def __init__(self, variables_file="data/variables_withExperts.xlsx"):
        self.variables_file = variables_file
        self.encoder = CountFrequencyEncoder(encoding_method='frequency', missing_values='ignore', unseen='ignore')
        self.scaler = RobustScaler()
        self.num_cols = []
        self.cat_cols = []
        self.medias = {}

    def fit(self, X, y=None):
        X_temp = X.copy()
        
        # Añadimos una variable nueva combinando cuota e ingresos mensuales
        if 'installment' in X_temp.columns and 'annual_inc' in X_temp.columns:
            X_temp['ratio_cuota_ingreso'] = X_temp['installment'] / ((X_temp['annual_inc'] / 12) + 1)
        
        # Separamos columnas numéricas y categóricas para tratarlas distinto
        self.num_cols = X_temp.select_dtypes(include=['number']).columns.tolist()
        self.cat_cols = X_temp.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Tratamiento de variables numéricas: rellenamos nulos y ajustamos el escalado
        if self.num_cols:
            self.medias = X_temp[self.num_cols].mean()
            X_temp[self.num_cols] = X_temp[self.num_cols].fillna(self.medias).fillna(0)
            self.scaler.fit(X_temp[self.num_cols])
            
        # Para las categóricas, primero rellenamos vacíos y luego entrenamos el encoder
        if self.cat_cols:
            X_temp[self.cat_cols] = X_temp[self.cat_cols].fillna('desconocido')
            self.encoder.variables = self.cat_cols  # indicamos explícitamente qué columnas codificar
            self.encoder.fit(X_temp)  # aprende las frecuencias usando todo el dataset
            
        return self

    def transform(self, X, y=None):
        X_trans = X.copy()
        
        # Generamos la misma variable nueva que en el fit
        if 'installment' in X_trans.columns and 'annual_inc' in X_trans.columns:
            X_trans['ratio_cuota_ingreso'] = X_trans['installment'] / ((X_trans['annual_inc'] / 12) + 1)

        # Aplicamos imputación y escalado a las variables numéricas
        if self.num_cols:
            X_trans[self.num_cols] = X_trans[self.num_cols].fillna(self.medias).fillna(0)
            X_trans[self.num_cols] = self.scaler.transform(X_trans[self.num_cols])

        # Aplicamos la codificación de frecuencia a las categóricas
        if self.cat_cols:
            X_trans[self.cat_cols] = X_trans[self.cat_cols].fillna('desconocido')
            X_trans = self.encoder.transform(X_trans)

        return X_trans