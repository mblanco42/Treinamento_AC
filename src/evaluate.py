import pickle
from sklearn.metrics import classification_report, confusion_matrix

def avaliar_no_teste(caminho_modelo, df_teste, features, target):
    with open(caminho_modelo, "rb") as f:
        modelo = pickle.load(f)

    X_test = df_teste[features]
    y_test = df_teste[target]
    y_pred = modelo.predict(X_test)

    print("\n[RESULTADO FINAL - CONJUNTO DE TESTE]")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
