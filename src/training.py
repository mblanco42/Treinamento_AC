import random
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def avaliar_gradient_boosting(df, target_col, feature_cols, M=10, k=3, random_state=42):
    """
    Avalia múltiplos modelos Gradient Boosting com seleção aleatória de features.
    """
    random.seed(random_state)
    resultados = []
    melhor_modelo = None

    for i in range(1, M + 1):
        X = df[feature_cols]
        y = df[target_col]

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.1, random_state=random_state + i, stratify=y
        )

        selected_features = random.sample(feature_cols, k)

        modelo = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1,
            max_depth=3, random_state=random_state + i
        )
        modelo.fit(X_train[selected_features], y_train)
        y_pred = modelo.predict(X_val[selected_features])
        f1_macro = f1_score(y_val, y_pred, average='macro')

        print(f"\n[Iteração {i}/{M}]")
        print(f"Features usadas: {selected_features}")
        print("Classification Report:")
        print(classification_report(y_val, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(y_val, y_pred))

        resultados.append((i, selected_features, f1_macro, modelo))

    resultados.sort(key=lambda x: x[2], reverse=True)
    melhor_iter, melhor_feats, melhor_f1, melhor_modelo = resultados[0]

    print("\nTop 5 melhores modelos:")
    for iteracao, feats, f1m, _ in resultados[:5]:
        print(f"Iteração {iteracao} - Features: {feats} - F1 Macro: {f1m:.4f}")

    # Salvar modelo
    joblib.dump(melhor_modelo, "models/modelo_final.pkl")

    return {
        'iteracao': melhor_iter,
        'features': melhor_feats,
        'f1_macro': melhor_f1
    }
