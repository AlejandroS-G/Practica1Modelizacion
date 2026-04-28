import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif

class Practica1Filtering(BaseEstimator, TransformerMixin):
    def __init__(self):
        # Nos quedamos con las 20 variables más relevantes según un test estadístico sencillo
        self.selector = SelectKBest(score_func=f_classif, k=20)

    def fit(self, X, y):
        # Por seguridad, sustituimos posibles NaN antes de aplicar el test
        X_safe = X.fillna(0)
        self.selector.fit(X_safe, y)
        return self

    def transform(self, X):
        # Volvemos a limpiar posibles valores faltantes igual que en el fit
        X_safe = X.fillna(0)
        
        # Aplicamos la selección de variables (esto devuelve un array)
        X_trans = self.selector.transform(X_safe)
        
        # Reconstruimos el DataFrame con las columnas que han sido seleccionadas
        cols = X.columns[self.selector.get_support()]
        return pd.DataFrame(X_trans, columns=cols, index=X.index)