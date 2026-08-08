import pickle, faiss, numpy as np, pathlib
import networkx as nx
from sentence_transformers import SentenceTransformer
from .config import EMBED_MODEL, EMBED_DIM, FAISS_DIR, GRAPH_DIR
from .loader import load_logs

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _embed(texts):
    return _get_model().encode(texts, show_progress_bar=False, normalize_embeddings=True)


def build_faiss() -> pathlib.Path:
    messages = load_logs()
    vecs = _embed([m["text"] for m in messages])
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(vecs.astype("float32"))
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    fp = FAISS_DIR / "semantic.index"
    faiss.write_index(index, str(fp))
    print(f"FAISS index built: {index.ntotal} vectors")
    return fp


def query_semantic(q: str, k: int = 5) -> list:
    idx = faiss.read_index(str(FAISS_DIR / "semantic.index"))
    qv = _embed([q])[0].astype("float32")
    D, I = idx.search(qv[None], k)
    messages = load_logs()
    results = []
    for rank, i in enumerate(I[0]):
        if 0 <= i < len(messages):
            msg = messages[i].copy()
            msg["score"] = float(D[0][rank])
            results.append(msg)
    return results


def shortest_entity_path(ent_a: str, ent_b: str, max_len: int = 4) -> list:
    graph_path = GRAPH_DIR / "bakery_graph.pkl"
    if not graph_path.exists():
        return []
    G = pickle.loads(graph_path.read_bytes())
    try:
        path = nx.shortest_path(G, f"ent::{ent_a}", f"ent::{ent_b}")
        return path if len(path) <= max_len else []
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def get_entity_messages(entity: str) -> list:
    graph_path = GRAPH_DIR / "bakery_graph.pkl"
    if not graph_path.exists():
        return []
    G = pickle.loads(graph_path.read_bytes())
    ent_node = f"ent::{entity.lower()}"
    if ent_node not in G:
        return []
    messages = load_logs()
    msg_ids = set()
    for pred in G.predecessors(ent_node):
        if pred.startswith("chat::"):
            msg_ids.add(pred.replace("chat::", ""))
    return [m for m in messages if m["id"] in msg_ids]
