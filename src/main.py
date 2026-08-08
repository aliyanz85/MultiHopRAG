"""
MultiHopRAG CLI - Build indices and run queries from the command line.
"""
import argparse
import sys


def cmd_build(args):
    from .graph_indexer import build_graph
    from .retriever import build_faiss

    print("Building knowledge graph...")
    build_graph()
    print("Building FAISS index...")
    build_faiss()
    print("All indices built successfully.")


def cmd_query(args):
    from .retriever import query_semantic, shortest_entity_path
    from .generator import answer, refine_query

    query = args.query
    max_steps = args.hops
    k = args.topk

    sub_queries = [query]
    all_contexts = []
    used_ids = set()

    for step in range(max_steps):
        current_query = sub_queries[-1]
        print(f"\n--- Hop {step + 1}: '{current_query}' ---")

        results = query_semantic(current_query, k=k)
        new_results = [r for r in results if r["id"] not in used_ids]

        if not new_results:
            print("No new results found. Stopping.")
            break

        all_contexts.extend(new_results)
        used_ids.update(r["id"] for r in new_results)
        print(f"  Retrieved {len(new_results)} new messages (total: {len(all_contexts)})")

        if step < max_steps - 1:
            refined = refine_query(query, new_results)
            if refined.strip().lower() == current_query.strip().lower():
                print("  Query converged. Stopping.")
                break
            sub_queries.append(refined)

    print("\n--- Generating Answer ---")
    response = answer(query, all_contexts)
    print(f"\nAnswer: {response}")
    print(f"\nSources ({len(all_contexts)} messages):")
    for ctx in all_contexts:
        print(f"  [{ctx['id']}] {ctx['sender']}: {ctx['text'][:80]}")


def main():
    parser = argparse.ArgumentParser(description="MultiHopRAG CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("build", help="Build graph and FAISS indices")

    q_parser = sub.add_parser("query", help="Run a multi-hop query")
    q_parser.add_argument("query", type=str, help="The question to ask")
    q_parser.add_argument("--hops", type=int, default=3, help="Max retrieval hops")
    q_parser.add_argument("--topk", type=int, default=5, help="Top-k per hop")

    args = parser.parse_args()
    if args.command == "build":
        cmd_build(args)
    elif args.command == "query":
        cmd_query(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
