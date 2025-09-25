# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 10:55:08 2025

@author: Matheus Blanco
"""

#os.chdir('C:\\Users\\Matheus Blanco\\OneDrive - ESTECH ESCO & ENGENHARIA LTDA\\Documentos\\modelos\\AC\\treino_ac')


import os
import re
import random
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

def carregar_dados(pasta):
    arquivos_csv = [arq for arq in os.listdir(pasta) if arq.endswith('.csv')]
    df_list = []
    for arquivo in arquivos_csv:
        match = re.search(r"id_(\d+)_inst_(\d+)", arquivo)
        if not match:
            continue
        id_val = int(match.group(1))
        inst_val = int(match.group(2))
        caminho = os.path.join(pasta, arquivo)
        df_temp = pd.read_csv(caminho)
        df_temp['id'] = id_val
        df_temp['inst'] = inst_val
        df_list.append(df_temp)
    df = pd.concat(df_list, ignore_index=True)
    return df

def criar_lags(df, n_lags=5):
    for i in range(1, n_lags+1):
        df[f"lag_temp_interna_{i}"] = df["temp_interna"].shift(i).fillna(df["temp_interna"].median())
        df[f"lag_temp_externa_{i}"] = df["temperatura_externa"].shift(i).fillna(df["temperatura_externa"].median())
    return df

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
    # joblib.dump(melhor_modelo, "models/modelo_final.pkl")

    return {
        'iteracao': melhor_iter,
        'features': melhor_feats,
        'f1_macro': melhor_f1
    }

# Obtém o diretório atual onde o código está rodando (script ou notebook)
pasta_atual = os.getcwd()
pasta_dados = os.path.join(pasta_atual, 'data')

# Carrega dados automaticamente da pasta 'data' dentro da pasta atual
df = carregar_dados(pasta_dados)

# Ajustes e limpeza
df['id_equipamento'] = pd.Categorical(df['id_equipamento'])
df["temp_interna"] = df["temp_interna"].fillna(df["temp_interna"].mean())
df["temperatura_externa"] = df["temperatura_externa"].fillna(df["temperatura_externa"].mean())
df["data_hora"] = pd.to_datetime(df["data_hora"])
df["hora_do_dia"] = df["data_hora"].dt.hour
df["delta"] = df["temperatura_externa"] - df["temp_interna"]
df['hora_do_dia'] = pd.Categorical(df['hora_do_dia'], categories=range(24), ordered=True)
df = criar_lags(df)
df = df[df['hora_do_dia'] != 0]

variaveis = [
    "id_equipamento", "temp_interna", "temperatura_externa", "hora_do_dia", "delta",
    "lag_temp_interna_1", "lag_temp_externa_1", "lag_temp_interna_2",
    "lag_temp_externa_2", "lag_temp_interna_3", "lag_temp_externa_3",
    "lag_temp_interna_4", "lag_temp_externa_4", "lag_temp_interna_5",
    "lag_temp_externa_5"
]

# Data mining
resultados = avaliar_gradient_boosting(df, target_col='ligado', M=70, k=5, feature_cols=variaveis)

print("\nMelhores features selecionadas:")
print(resultados['features'])

resultados['f1_macro']

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Separar os dados pelas classes
classe_0 = df_treino[df_treino['ligado'] == 0]
classe_1 = df_treino[df_treino['ligado'] == 1]

# Plotar os pontos de cada classe
ax.scatter(
    classe_0['temp_interna'],
    classe_0['lag_temp_interna_4'],
    classe_0['lag_temp_externa_3'],
    c='blue', label='Ligado = 0', alpha=0.5, s=10
)

ax.scatter(
    classe_1['temp_interna'],
    classe_1['lag_temp_interna_4'],
    classe_1['lag_temp_externa_3'],
    c='red', label='Ligado = 1', alpha=0.5, s=10
)

# Eixos
ax.set_xlabel('Temp Interna', labelpad=12)
ax.set_ylabel('Lag4 Temp Interna', labelpad=12)
ax.set_zlabel('Lag3 Temp Externa', labelpad=14)

# Ajustar o ângulo da visualização
ax.view_init(elev=20, azim=135)  # <- isso muda a posição da "câmera"

# Título e legenda
ax.set_title('Scatter 3D: Temp Interna x Lag4 x Lag3')
ax.legend()

plt.tight_layout()
plt.show()



# Proporções
train_frac = 0.7
val_frac = 0.1
test_frac = 0.2

# Tamanhos absolutos
n_total = len(df)
n_train = int(n_total * train_frac)
n_val = int(n_total * val_frac)

# Divisão sequencial (sem embaralhar)
df_treino = df.iloc[:n_train]
df_val = df.iloc[n_train:n_train + n_val]
df_teste = df.iloc[n_train + n_val:]


print('Dimensões:\n')
print('\nTreino: ', df_treino.shape)
print('\nValidação: ', df_val.shape)
print('\nTeste: ', df_teste.shape)

param_grid = {
    'n_estimators': [200],        # Médio porte para evitar overfitting e tempo longo
    'max_depth': [3, 5, 7],                 # Profundidades pequenas a moderadas para evitar overfitting
    'min_samples_split': [10, 30, 50],      # Evitar splits em grupos muito pequenos
    'min_samples_leaf': [5, 10, 20],        # Folhas com tamanho razoável para estabilidade
    'learning_rate': [0.05, 0.1, 0.2]       # Taxas variadas para balancear rapidez e precisão
}

grid_search = GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_grid=param_grid,
    cv=3,
    scoring='roc_auc',
    verbose=0,
    n_jobs=-1
)

# 6. Treinamento
grid_search.fit(df_treino[resultados['features']], df_treino.ligado)


########################################
## MLFLOW ####
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import numpy as np


os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://164.90.253.107:9000"   # ex: http://164.90.253.107:9000 ou hostname interno
os.environ["AWS_ACCESS_KEY_ID"] = "estech77"
os.environ["AWS_SECRET_ACCESS_KEY"] = "evs741oACEp6"

# Configura o MLflow
mlflow.set_tracking_uri("http://164.90.253.107:5000")
mlflow.set_experiment("AC")


import numpy as np


# Monta métricas a serem logadas
metrics = {
    "f1_val": np.round(f1_score(df_val.ligado, grid_search.predict(df_val[resultados['features']])), decimals=2),
    "f1_test": np.round(f1_score(df_teste.ligado, grid_search.predict(df_teste[resultados['features']])), decimals=2),
}
metrics


from mlflow.models import infer_signature



df_teste['id_equipamento'] = df_teste['id_equipamento'].astype(str)
df_teste['id'] = df_teste['id'].astype(str)
df_teste['data_hora'] = pd.to_datetime(df_teste['data_hora'])


input_example = df_teste[resultados['features']].iloc[:5]  # 5 primeiros exemplos

signature = infer_signature(
    df_teste[resultados['features']],
    grid_search.predict(df_teste[resultados['features']])
)

#grid_search.best_estimator_.get_params()

# Nome da execução e caminho do artefato
run_name = "ac_gradient"
artifact_path = "ac_gradient"

# Inicia run no MLflow
with mlflow.start_run(run_name=run_name) as run:
    mlflow.log_params(grid_search.best_estimator_.get_params())
    mlflow.log_metrics(metrics)

    # Loga modelo com input_example tratado
    mlflow.sklearn.log_model(
        sk_model=grid_search.best_estimator_,
        input_example=input_example,
        name=artifact_path,
        signature=signature
    )

    print(f"Run registrada em: {mlflow.get_tracking_uri()}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}")


