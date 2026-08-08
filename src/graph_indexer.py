import networkx as nx
import spacy, pathlib, pickle
from .config import GRAPH_DIR
from .loader import load_logs

NLP = None


def _get_nlp():
    global NLP
    if NLP is None:
        NLP = spacy.load("en_core_web_sm")
    return NLP


def build_graph() -> pathlib.Path:
    """
    Heterogeneous Graph Indexing:
      - chat-node  (id: chat::<msg_id>)
      - entity-node (id: ent::<lemma>)
      - edges: CHAT-contains-ENTITY
      - edges: ENTITY-cooccur-ENTITY (same message)
    """
    nlp = _get_nlp()
    G = nx.MultiDiGraph(name="bakery_deliver_KG")

    messages = load_logs()
    for msg in messages:
        chat_node = f"chat::{msg['id']}"
        G.add_node(chat_node, type="chat", text=msg["text"], date=msg["date"], sender=msg["sender"])

        doc = nlp(msg["text"])
        entities = {ent.text.strip(): ent.label_ for ent in doc.ents}
        for ent_text, ent_label in entities.items():
            ent_node = f"ent::{ent_text.lower()}"
            G.add_node(ent_node, type="entity", label=ent_label)
            G.add_edge(chat_node, ent_node, role="contains")

        ent_nodes = list({f"ent::{e.lower()}" for e in entities})
        for i in range(len(ent_nodes)):
            for j in range(i + 1, len(ent_nodes)):
                G.add_edge(ent_nodes[i], ent_nodes[j], role="cooccur")

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    out_file = GRAPH_DIR / "bakery_graph.pkl"
    with out_file.open("wb") as f:
        pickle.dump(G, f)
    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return out_file
