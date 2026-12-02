from sklearn.linear_model import LogisticRegression


def entrenar_regresion(X, etiquetas):
    print("Entrenando regresión logística")
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(X, etiquetas)


def puntuar_regresion(modelo, X):
    print("Puntuando con regresión logística")
    return modelo.predict_proba(X)[:, 1]
