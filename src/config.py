"""Configuración central del proyecto de embeddings duales."""
from pathlib import Path

# ── Rutas base ──
ROOT = Path(__file__).parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

# ── Archivos de datos (reutilizados del proyecto anterior) ──
HISTORIAL_PATH = DATA_PROC / "historial_usuarios.pkl"
EMBEDDINGS_PATH = DATA_PROC / "producto_embeddings.npy"   # FastText (para tabla congelada)
PRODUCT_IDS_PATH = DATA_PROC / "producto_ids.npy"
NEGATIVOS_VAL = DATA_PROC / "negativos_val.pkl"
NEGATIVOS_TEST = DATA_PROC / "negativos_test.pkl"
TOKENIZER_PATH = DATA_PROC / "bpe_tokenizer.json"

# ── FastText (apunta al de tu proyecto anterior para no duplicar 7GB) ──
FASTTEXT_BIN = Path.home() / "tesis-bpe-cnn1d" / "data" / "raw" / "wiki-news-300d-1M-subword.bin"

# ── Checkpoints ──
MODELO_BEST = EXPERIMENTS / "mejor_modelo_dual.pt"

# ── Hiperparámetros del modelo ──
EMB_DIM = 300            # dimensión de cada tabla de embeddings
N_FILTERS = 256          # filtros por bloque convolucional
DROPOUT = 0.3
SEQ_LEN = 10

# ── Combinación de embeddings duales ──
# Opciones: "sum", "concat", "gate"
COMBINE_MODE = "gate"  # empezamos con concat (más expresivo)

# ── Entrenamiento ──
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
N_NEG_TRAIN = 4
N_NEG_EVAL = 99
EPOCHS = 120
PATIENCE = 16
EVAL_EVERY = 2
TOP_K = 10
SEED = 42

# ── Verificación de rutas al importar ──
def verificar_rutas():
    archivos = {
        "Historial": HISTORIAL_PATH,
        "Embeddings FastText": EMBEDDINGS_PATH,
        "Product IDs": PRODUCT_IDS_PATH,
        "Negativos val": NEGATIVOS_VAL,
        "Negativos test": NEGATIVOS_TEST,
        "FastText .bin": FASTTEXT_BIN,
    }
    print("Verificación de rutas:")
    todo_ok = True
    for nombre, path in archivos.items():
        existe = path.exists()
        estado = "✅" if existe else "❌"
        print(f"  {estado} {nombre}: {path}")
        if not existe:
            todo_ok = False
    return todo_ok

if __name__ == "__main__":
    verificar_rutas()

# ── Variables de preprocesamiento (para data_processing.py) ──
MIN_ORDENES_USUARIO = 5      # mínimo de órdenes por usuario para incluirlo

# ── Variables de tokenización BPE (para tokenization.py) ──
VOCAB_SIZE_BPE = 8000        # tamaño del vocabulario BPE
MIN_APARICIONES_PROD = 5    # frecuencia minima de un producto
