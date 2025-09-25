# -*- coding: utf-8 -*-
"""
Created on Mon Sep  1 09:51:27 2025

@author: Matheus Blanco
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D

def salvar_boxplots(dados, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    for var in ["temp_interna", "temperatura_externa"]:
        plt.figure()
        sns.boxplot(y=var, x="ligado", data=dados)
        plt.title(f"Boxplot {var}")
        plt.savefig(f"{out_dir}/boxplot_{var}.png")
        plt.close()

def salvar_heatmap(dados, variaveis, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(10,8))
    sns.heatmap(dados[variaveis].corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": 0.8})
    plt.title("Matriz de Correlação")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/heatmap_correlacao.png")
    plt.close()

def salvar_scatterplot(dados, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure()
    sns.scatterplot(data=dados, x="temperatura_externa", y="temp_interna", hue="ligado", palette="Set1", alpha=0.7)
    plt.title("Scatterplot Temp Ext x Int (ligado)")
    plt.savefig(f"{out_dir}/scatter_temp.png")
    plt.close()

def salvar_3d_plot(dados, out_dir="figures"):
    os.makedirs(out_dir, exist_ok=True)
    fig = plt.figure(figsize=(10,7))
    ax = fig.add_subplot(111, projection="3d")
    cores = dados["ligado"].map({0:"blue", 1:"red"})
    ax.scatter(dados["temperatura_externa"], dados["temp_interna"], dados["lag_temp_interna_1"], c=cores, alpha=0.6)
    ax.set_xlabel("Temp Externa"); ax.set_ylabel("Temp Interna"); ax.set_zlabel("Lag1 Temp Interna")
    ax.set_title("Scatter 3D: Lag1 x Interna x Externa")
    legenda = [Line2D([0],[0], marker="o", color="w", label="Ligado=0", markerfacecolor="blue", markersize=8),
               Line2D([0],[0], marker="o", color="w", label="Ligado=1", markerfacecolor="red", markersize=8)]
    ax.legend(handles=legenda, title="Ligado")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/scatter3d.png")
    plt.close()
