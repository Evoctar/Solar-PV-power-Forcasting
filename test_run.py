import sys
print("Test script starting...", flush=True)
try:
    import preprocessing
    print("Imported preprocessing", flush=True)
    import feature_engineering
    print("Imported feature_engineering", flush=True)
    import models
    print("Imported models", flush=True)
    import evaluation
    print("Imported evaluation", flush=True)
except Exception as e:
    print(f"Import failed: {e}", flush=True)

print("Test script finished.", flush=True)
