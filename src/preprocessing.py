import os, re
import pandas as pd

def carregar_dados(pasta):
    arquivos_csv = [arq for arq in os.listdir(pasta) if arq.endswith('.csv')]
    print(f"[INFO] {len(arquivos_csv)} arquivos .csv encontrados em {pasta}")

    df_list = []
    for arquivo in arquivos_csv:
        match = re.search(r"id_(\d+)_inst_(\d+)", arquivo)
        if not match:
            print(f"[AVISO] Nome do arquivo fora do padrão: {arquivo}")
            continue

        id_val = int(match.group(1))
        inst_val = int(match.group(2))
        caminho = os.path.join(pasta, arquivo)
        try:
            df_temp = pd.read_csv(caminho)
            df_temp['id'] = id_val
            df_temp['inst'] = inst_val
            df_list.append(df_temp)
        except Exception as e:
            print(f"[ERRO] Falha ao carregar {arquivo}: {e}")

    if not df_list:
        raise ValueError("Nenhum arquivo válido foi carregado.")

    df = pd.concat(df_list, ignore_index=True)
    print(f"[INFO] Dados carregados: {df.shape[0]} linhas × {df.shape[1]} colunas")
    return df

def criar_lags(df, n_lags=5):
    df = df.copy()
    for i in range(1, n_lags + 1):
        df[f"lag_temp_interna_{i}"] = df["temp_interna"].shift(i).fillna(df["temp_interna"].median())
        df[f"lag_temp_externa_{i}"] = df["temperatura_externa"].shift(i).fillna(df["temperatura_externa"].median())
    return df
