"""Bank annual report RAG: ingestion, chunking, FAISS retrieval, grounded generation, evaluation."""
import os as _os
import sys as _sys

# The pip wheels of torch and faiss-cpu for macOS each bundle their own libomp.dylib. Loading both aborts
# the process ("OMP: Error #15") unless duplicate runtimes are allowed. Because OpenMP warns that this can in
# principle produce wrong results, tests/test_embeddings_index.py::test_faiss_matches_numpy_bruteforce and
# scripts/run_retrieval_eval.py verify FAISS results against an exact NumPy computation.
if _sys.platform == "darwin":
    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
