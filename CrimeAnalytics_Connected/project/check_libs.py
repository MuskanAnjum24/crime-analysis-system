modules = [
    "warnings",
    "itertools",
    "pandas",
    "numpy",
    "matplotlib",
    "seaborn",
    "tqdm",
    "statsmodels",
    "sklearn",
    "prophet"
]

for module in modules:
    try:
        __import__(module)
        print(f"{module} ✅ Installed")
    except ImportError:
        print(f"{module} ❌ Not Installed")