"""
Calcula la esparsidad de la matriz usuario-producto.

Esparsidad = (1 - interacciones_reales / (n_usuarios * n_productos)) * 100

Calcula DOS valores:
  - ANTES de filtros: sobre el dataset crudo de Instacart
  - DESPUES de filtros: sobre el historial procesado (lo que usa el modelo)

Asi resuelves cual numero va en cada parte del documento.

Uso:
    python calcular_esparsidad.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

src_path = str(Path.home() / "tesis-dual-embeddings" / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from config import HISTORIAL_PATH, PRODUCT_IDS_PATH, DATA_RAW, DATA_PROC


def esparsidad(n_interacciones, n_usuarios, n_productos):
    """Calcula esparsidad en porcentaje."""
    total_celdas = n_usuarios * n_productos
    densidad = n_interacciones / total_celdas
    return (1 - densidad) * 100, densidad * 100


def main():
    print("="*70)
    print("CALCULO DE ESPARSIDAD DE LA MATRIZ USUARIO-PRODUCTO")
    print("="*70)

    # ───────── DESPUES DE FILTROS (historial procesado) ─────────
    print("\n[1] DESPUES de filtros (historial que usa el modelo):")
    historial = pd.read_pickle(HISTORIAL_PATH)
    producto_ids = np.load(PRODUCT_IDS_PATH)

    n_usuarios = len(historial)
    n_productos = len(producto_ids)

    # Contar interacciones reales (cada producto en train + val + test por usuario)
    n_interacciones = 0
    for _, row in historial.iterrows():
        # train es lista, val y test son productos individuales
        n_interacciones += len(set(row['train']))
        if pd.notna(row.get('val')): n_interacciones += 1
        if pd.notna(row.get('test')): n_interacciones += 1

    esp, dens = esparsidad(n_interacciones, n_usuarios, n_productos)
    print(f"  Usuarios:       {n_usuarios:,}")
    print(f"  Productos:      {n_productos:,}")
    print(f"  Interacciones:  {n_interacciones:,}")
    print(f"  Celdas totales: {n_usuarios * n_productos:,}")
    print(f"  Densidad:       {dens:.4f}%")
    print(f"  >>> ESPARSIDAD (despues de filtros): {esp:.4f}%")

    # ───────── ANTES DE FILTROS (dataset crudo) ─────────
    print("\n[2] ANTES de filtros (dataset crudo de Instacart):")
    try:
        orders = pd.read_csv(DATA_RAW / "orders.csv")
        order_products_prior = pd.read_csv(DATA_RAW / "order_products__prior.csv")
        order_products_train = pd.read_csv(DATA_RAW / "order_products__train.csv")

        # Unir las interacciones producto-orden con usuario
        op = pd.concat([order_products_prior, order_products_train])
        op = op.merge(orders[['order_id', 'user_id']], on='order_id')

        n_usuarios_raw = orders['user_id'].nunique()
        n_productos_raw = op['product_id'].nunique()
        # Interacciones unicas usuario-producto
        n_inter_raw = op[['user_id', 'product_id']].drop_duplicates().shape[0]

        esp_raw, dens_raw = esparsidad(n_inter_raw, n_usuarios_raw, n_productos_raw)
        print(f"  Usuarios:       {n_usuarios_raw:,}")
        print(f"  Productos:      {n_productos_raw:,}")
        print(f"  Interacciones (unicas u-p): {n_inter_raw:,}")
        print(f"  Densidad:       {dens_raw:.4f}%")
        print(f"  >>> ESPARSIDAD (antes de filtros): {esp_raw:.4f}%")
    except FileNotFoundError as e:
        print(f"  ⚠️ No se encontraron los CSVs crudos: {e}")
        print(f"  (Solo se calculo la esparsidad despues de filtros)")

    print("\n" + "="*70)
    print("USA ESTOS NUMEROS EN EL DOCUMENTO (no los inventados)")
    print("="*70)


if __name__ == "__main__":
    main()
