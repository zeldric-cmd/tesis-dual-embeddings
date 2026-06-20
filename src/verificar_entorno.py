"""Verificación del entorno de desarrollo."""
import sys
print(f"Python: {sys.version}")
print("=" * 60)

dependencias = {
    "torch": "PyTorch",
    "numpy": "NumPy",
    "pandas": "Pandas",
    "sklearn": "scikit-learn",
    "scipy": "SciPy",
    "tokenizers": "HuggingFace Tokenizers",
    "fasttext": "FastText",
    "tqdm": "tqdm",
    "statsmodels": "statsmodels",
    "matplotlib": "Matplotlib",
}

for mod, nombre in dependencias.items():
    try:
        m = __import__(mod)
        version = getattr(m, "__version__", "?")
        print(f"OK  {nombre:25s} {version}")
    except ImportError as e:
        print(f"--  {nombre:25s} NO INSTALADO: {e}")

print("=" * 60)

# Verificación específica de GPU
try:
    import torch
    print(f"\nCUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"   CUDA: {torch.version.cuda}")
        print(f"   cuDNN: {torch.backends.cudnn.version()}")
        print(f"   Compute capability: sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}")
except Exception as e:
    print(f"\nError con CUDA: {e}")

# Test rapido de tensores en GPU
try:
    x = torch.randn(1000, 1000).cuda()
    y = x @ x.T
    print(f"\nTest GPU: multiplicacion matricial 1000x1000 OK")
except Exception as e:
    print(f"\nTest GPU fallo: {e}")
