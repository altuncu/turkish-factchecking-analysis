import sys

from src.pipeline import run_pipeline

if __name__ == "__main__":
    # optional: --precompute embeddings|language|export_tr
    arg = sys.argv[sys.argv.index("--precompute") + 1] if "--precompute" in sys.argv else None
    run_pipeline(arg)
