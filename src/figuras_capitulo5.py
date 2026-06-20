"""
FIGURAS DEL CAPITULO 5 
Genera:
  1. comparativa_baselines.png  -> Exp 1 (warm, 4 modelos)
  2. cold_start.png             -> Exp 2 (warm vs cold, 4 modelos)
  3. ablacion.png               -> Exp 3 (warm vs cold, 4 variantes)
  4. cobertura_oov.png          -> Exp 4 (BPE vs palabras, por producto)

Lee de:
  - results/tabla_5_2_completa.json
  - results/ablacion_dual.json
  - results/cobertura_oov.json

Uso:
    python figuras_capitulo5.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "tesis-dual-embeddings"
RESULTS = ROOT / "results"
IMG = ROOT / "Imagenes" / "Capitulo5"
IMG.mkdir(parents=True, exist_ok=True)

C_HR   = "#2c6fbb"   # azul fuerte
C_MRR  = "#7aa8d6"   # azul medio
C_NDCG = "#b7d0e8"   # azul claro
C_WARM = "#2c6fbb"   # warm
C_COLD = "#d98a3d"   # cold (naranja)
C_BPE  = "#2c6fbb"   # BPE
C_WORD = "#c44e52"   # palabras (rojo)


def cargar(nombre):
    with open(RESULTS / nombre) as f:
        return json.load(f)


def barras_valor(ax, barras, fmt="{:.3f}", fs=7.5):
    """Anota el valor encima de cada barra."""
    for b in barras:
        h = b.get_height()
        ax.annotate(fmt.format(h),
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fs)


def estilo(ax):
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# FIGURA 1 - comparativa_baselines.png (Exp 1, warm)
def figura_comparativa():
    data = cargar("tabla_5_2_completa.json")
    modelos = ["Item-CF", "Dual", "POP", "TF-IDF"]
    etiq = ["Item-CF", "Dual (prop.)", "POP", "TF-IDF"]
    hr   = [data[m]["warm"]["HR@10"]   for m in modelos]
    mrr  = [data[m]["warm"]["MRR@10"]  for m in modelos]
    ndcg = [data[m]["warm"]["NDCG@10"] for m in modelos]

    x = np.arange(len(modelos)); w = 0.26
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w, hr,   w, label="HR@10",   color=C_HR)
    b2 = ax.bar(x,     mrr,  w, label="MRR@10",  color=C_MRR)
    b3 = ax.bar(x + w, ndcg, w, label="NDCG@10", color=C_NDCG)
    for bb in (b1, b2, b3):
        barras_valor(ax, bb)
    ax.set_ylabel("Valor de la métrica", fontsize=11)
    ax.set_title("Evaluación comparativa en warm-start (Instacart 2017)", fontsize=12)
    ax.set_xticks(x); ax.set_xticklabels(etiq, fontsize=10)
    ax.set_ylim(0, 1.0); ax.legend(fontsize=10, loc="upper right")
    estilo(ax)
    plt.tight_layout()
    plt.savefig(IMG / "comparativa_baselines.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[1/4] comparativa_baselines.png")


# FIGURA 2 - cold_start.png (Exp 2, warm vs cold)

def figura_cold_start():
    data = cargar("tabla_5_2_completa.json")
    modelos = ["Dual", "TF-IDF", "Item-CF", "POP"]
    etiq = ["Dual (prop.)", "TF-IDF", "Item-CF", "POP"]
    warm = [data[m]["warm"]["HR@10"] for m in modelos]
    cold = [data[m]["cold"]["HR@10"] for m in modelos]

    x = np.arange(len(modelos)); w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, warm, w, label="HR@10 warm-start", color=C_WARM)
    b2 = ax.bar(x + w/2, cold, w, label="HR@10 cold-start", color=C_COLD)
    barras_valor(ax, b1); barras_valor(ax, b2)
    ax.set_ylabel("HR@10", fontsize=11)
    ax.set_title("Inicio en frío de ítem: warm-start vs cold-start", fontsize=12)
    ax.set_xticks(x); ax.set_xticklabels(etiq, fontsize=10)
    ax.set_ylim(0, 1.0); ax.legend(fontsize=10, loc="upper right")
    estilo(ax)
    plt.tight_layout()
    plt.savefig(IMG / "cold_start.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[2/4] cold_start.png")



# FIGURA 3 - ablacion.png (Exp 3, warm vs cold, 4 variantes)
def figura_ablacion():
    data = cargar("ablacion_dual.json")
    # Orden y etiquetas legibles
    claves = ["A_completo", "B_sin_colddropout", "C_sin_congelada", "D_modo_sum"]
    etiq = ["Completo", "Sin cold\ndropout", "Sin tabla\ncongelada", "Suma\n(vs gate)"]
    warm = [data[k]["warm"]["HR@10"] for k in claves]
    cold = [data[k]["cold"]["HR@10"] for k in claves]

    x = np.arange(len(claves)); w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, warm, w, label="HR@10 warm-start", color=C_WARM)
    b2 = ax.bar(x + w/2, cold, w, label="HR@10 cold-start", color=C_COLD)
    barras_valor(ax, b1); barras_valor(ax, b2)
    ax.set_ylabel("HR@10", fontsize=11)
    ax.set_title("Estudio de ablación: contribución por componente", fontsize=12)
    ax.set_xticks(x); ax.set_xticklabels(etiq, fontsize=9.5)
    ax.set_ylim(0, 1.0); ax.legend(fontsize=10, loc="upper right")
    estilo(ax)
    plt.tight_layout()
    plt.savefig(IMG / "ablacion.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[3/4] ablacion.png")


# FIGURA 4 - cobertura_oov.png (Exp 4, BPE vs palabras por producto)
def figura_oov():
    data = cargar("cobertura_oov.json")
    productos = data["productos"]
    # Nombres cortos para el eje (primeras 2 palabras)
    nombres = [" ".join(p["producto"].split()[:2]) for p in productos]
    bpe  = [p["cobertura_bpe"]  for p in productos]
    word = [p["cobertura_word"] for p in productos]

    y = np.arange(len(productos)); h = 0.38
    fig, ax = plt.subplots(figsize=(10, 7))
    b1 = ax.barh(y + h/2, bpe,  h, label="BPE + FastText", color=C_BPE)
    b2 = ax.barh(y - h/2, word, h, label="Palabras completas", color=C_WORD)

    
    for b in list(b1) + list(b2):
        ancho = b.get_width()
        ax.annotate(f"{ancho:.0f}%",
                    xy=(ancho, b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5)

    ax.set_xlabel("Cobertura de representación (%)", fontsize=11)
    ax.set_title("Cobertura de vocabulario abierto: BPE + FastText vs palabras completas",
                 fontsize=12)
    ax.set_yticks(y); ax.set_yticklabels(nombres, fontsize=9)
    ax.set_xlim(0, 115)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Linea de promedio
    prom_bpe = data["promedio_bpe"]
    prom_word = data["promedio_word"]
    ax.axvline(prom_word, color=C_WORD, linestyle=":", alpha=0.6)
    ax.text(prom_word, len(productos) - 0.3, f"prom. {prom_word:.1f}%",
            color=C_WORD, fontsize=8, ha="center")

    plt.tight_layout()
    plt.savefig(IMG / "cobertura_oov.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("[4/4] cobertura_oov.png")


def main():
    print("Generando figuras del Capitulo 5...")
    print(f"Salida: {IMG}\n")
    figura_comparativa()
    figura_cold_start()
    figura_ablacion()
    figura_oov()
    print(f"\nListo. 4 figuras guardadas en {IMG}")


if __name__ == "__main__":
    main()
