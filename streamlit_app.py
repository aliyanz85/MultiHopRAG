import streamlit as st
from src.config import RAW_TXT_DIR, FAISS_DIR, GRAPH_DIR
from src.loader import load_logs
from src.retriever import build_faiss, query_semantic, shortest_entity_path, get_entity_messages
from src.generator import answer, refine_query
from src.graph_indexer import build_graph
import os

st.set_page_config(page_title="MultiHopRAG - Bakery Delivery", layout="centered")

# Sidebar
with st.sidebar:
    st.header("Administration")
    if st.button("Rebuild Indices"):
        with st.spinner("Building graph index..."):
            build_graph()
        with st.spinner("Building FAISS index..."):
            build_faiss()
        st.success("Indices rebuilt successfully!")

    st.divider()
    st.subheader("Settings")
    max_hops = st.slider("Max retrieval hops", 1, 5, 3)
    top_k = st.slider("Results per hop (top-k)", 3, 10, 5)

    st.divider()
    st.subheader("Dataset Info")
    try:
        msgs = load_logs()
        st.metric("Total Messages", len(msgs))
        senders = set(m["sender"] for m in msgs)
        st.metric("Unique Senders", len(senders))
        dates = set(m["date"] for m in msgs)
        st.metric("Log Files", len(dates))
    except Exception as e:
        st.warning(f"Could not load logs: {e}")


def check_indices_exist():
    faiss_ok = (FAISS_DIR / "semantic.index").exists()
    graph_ok = (GRAPH_DIR / "bakery_graph.pkl").exists()
    return faiss_ok and graph_ok


def iterative_query_semantic(query, max_steps=3, k=5):
    """MultiHopRAG iterative chain-of-retrieval with graph path discovery."""
    sub_queries = [query]
    all_contexts = []
    used_ids = set()
    hop_details = []

    for step in range(max_steps):
        current_query = sub_queries[-1]
        results = query_semantic(current_query, k=k)

        new_results = [r for r in results if r["id"] not in used_ids]
        if not new_results:
            hop_details.append({
                "hop": step + 1,
                "query": current_query,
                "new_results": 0,
                "status": "No new results - stopped"
            })
            break

        all_contexts.extend(new_results)
        used_ids.update(r["id"] for r in new_results)

        hop_details.append({
            "hop": step + 1,
            "query": current_query,
            "new_results": len(new_results),
            "status": "Retrieved"
        })

        if step < max_steps - 1:
            try:
                refined = refine_query(query, new_results)
                if refined.strip().lower() == current_query.strip().lower():
                    hop_details[-1]["status"] = "Query converged - stopped"
                    break
                sub_queries.append(refined)
            except Exception:
                break

    return all_contexts, hop_details


# Main interface
st.title("Bakery Deliver MultiHopRAG")
st.markdown("Ask complex multi-hop questions about your delivery logs. "
            "The system iteratively retrieves and refines to find connected information.")

if not check_indices_exist():
    st.warning("Indices not found. Click **Rebuild Indices** in the sidebar to build them first.")

query = st.text_input("Enter your question:", placeholder="e.g. What products did Ahmed deliver to hotels?")

if st.button("Ask", type="primary") and query:
    if not check_indices_exist():
        st.error("Please build indices first using the sidebar button.")
    else:
        with st.spinner("Running multi-hop retrieval..."):
            contexts, hop_details = iterative_query_semantic(query, max_steps=max_hops, k=top_k)

        with st.spinner("Generating answer..."):
            response = answer(query, contexts)

        st.subheader("Answer")
        st.write(response)

        # Show retrieval chain details
        with st.expander("Chain-of-Retrieval Details", expanded=False):
            for hop in hop_details:
                status_icon = "+" if hop["status"] == "Retrieved" else "~"
                st.markdown(f"**Hop {hop['hop']}** [{status_icon}] Query: *{hop['query']}*")
                st.markdown(f"  - New results: {hop['new_results']} | Status: {hop['status']}")

        # Show sources
        st.subheader(f"Sources ({len(contexts)} messages)")
        for ctx in contexts:
            st.markdown(f"- **[{ctx['id']}]** {ctx['sender']} ({ctx['date']}): {ctx['text']}")
