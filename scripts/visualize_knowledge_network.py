#!/usr/bin/env python3
"""
Visualize the knowledge network in detail
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from llm_bayes.graph_rag_system import create_knowledge_base
import warnings
warnings.filterwarnings('ignore')


def create_detailed_visualization():
    """Create a detailed visualization of the knowledge network"""

    # Create knowledge base
    rag = create_knowledge_base()
    rag.build_similarity_network(threshold=0.2)  # Lower threshold for more connections
    rag.detect_communities()

    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))

    # Main network plot
    ax1 = plt.subplot(2, 3, (1, 4))

    G = rag.similarity_graph
    pos = nx.spring_layout(G, k=3, iterations=100, seed=42)

    # Get edge weights for thickness
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]

    # Node colors by domain
    domain_colors = {
        'medical_diagnosis': '#FF6B6B',
        'medical_icu': '#FF9999',
        'biology_signaling': '#4ECDC4',
        'biology_genetics': '#45B3B0',
        'finance_risk': '#FFE66D',
        'meteorology': '#95E1D3',
        'economics': '#A8E6CF'
    }

    node_colors = [domain_colors.get(rag.examples[node].domain, '#CCCCCC')
                   for node in G.nodes()]

    # Node sizes by degree centrality
    centrality = nx.degree_centrality(G)
    node_sizes = [3000 * centrality.get(node, 0.1) + 1000 for node in G.nodes()]

    # Draw edges with varying thickness
    for (u, v), w in zip(edges, weights):
        ax1.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                'k-', alpha=w*0.5, linewidth=w*3)

    # Draw nodes
    for i, node in enumerate(G.nodes()):
        ax1.scatter(pos[node][0], pos[node][1],
                   s=node_sizes[i], c=[node_colors[i]],
                   alpha=0.9, edgecolors='black', linewidth=2, zorder=5)

        # Add labels
        ex = rag.examples[node]
        label = f"{ex.id}\n{len(ex.variables)} vars\n{len(ex.edges)} edges"
        ax1.annotate(label, (pos[node][0], pos[node][1]),
                    ha='center', va='center', fontsize=9, fontweight='bold')

    ax1.set_title("Knowledge Network: Example Similarity Graph\n(Edge thickness = similarity strength)",
                 fontsize=14, fontweight='bold')
    ax1.axis('off')

    # Similarity matrix
    ax2 = plt.subplot(2, 3, 2)

    node_list = list(G.nodes())
    n = len(node_list)
    sim_matrix = np.zeros((n, n))

    for i, node1 in enumerate(node_list):
        for j, node2 in enumerate(node_list):
            if G.has_edge(node1, node2):
                sim_matrix[i, j] = G[node1][node2]['weight']
            elif i == j:
                sim_matrix[i, j] = 1.0

    im = ax2.imshow(sim_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xticklabels(node_list, rotation=45, ha='right')
    ax2.set_yticklabels(node_list)
    ax2.set_title("Similarity Matrix", fontweight='bold')
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # Network statistics
    ax3 = plt.subplot(2, 3, 3)
    ax3.axis('off')

    stats_text = "Network Statistics\n" + "="*25 + "\n\n"
    stats_text += f"Total Examples: {len(G.nodes())}\n"
    stats_text += f"Total Connections: {len(G.edges())}\n"
    stats_text += f"Network Density: {nx.density(G):.3f}\n"
    stats_text += f"Avg Clustering: {nx.average_clustering(G):.3f}\n\n"

    # Hub analysis
    hubs = rag.identify_hubs(top_k=3)
    stats_text += "Hub Nodes (High Degree):\n"
    for hub in hubs:
        stats_text += f"  • {hub}: {G.degree(hub)} connections\n"

    # Bridge analysis
    bridges = rag.identify_bridges()
    stats_text += f"\nBridge Nodes: {len(bridges)}\n"

    # Community analysis
    communities = {}
    if rag.communities:
        for node, comm in rag.communities.items():
            if comm not in communities:
                communities[comm] = []
            communities[comm].append(node)

        stats_text += f"\nCommunities: {len(communities)}\n"
        for comm_id, members in communities.items():
            stats_text += f"  Community {comm_id}: {', '.join(members[:3])}\n"

    ax3.text(0.1, 0.9, stats_text, transform=ax3.transAxes,
            fontsize=11, verticalalignment='top', family='monospace')

    # Domain distribution
    ax4 = plt.subplot(2, 3, 5)

    domains = [rag.examples[node].domain for node in G.nodes()]
    domain_counts = {}
    for d in domains:
        domain_counts[d] = domain_counts.get(d, 0) + 1

    colors_list = [domain_colors.get(d, '#CCCCCC') for d in domain_counts.keys()]
    ax4.bar(range(len(domain_counts)), list(domain_counts.values()),
            color=colors_list, edgecolor='black', linewidth=1)
    ax4.set_xticks(range(len(domain_counts)))
    ax4.set_xticklabels([d.replace('_', '\n') for d in domain_counts.keys()],
                        rotation=45, ha='right')
    ax4.set_ylabel('Number of Examples')
    ax4.set_title('Domain Distribution', fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)

    # Example retrieval demonstration
    ax5 = plt.subplot(2, 3, 6)
    ax5.axis('off')

    # Show example retrieval for a medical query
    query_desc = "Medical diagnosis with symptoms"
    query_vars = ["symptom1", "symptom2", "disease"]

    retrieved = rag.retrieve_examples(query_desc, query_vars, n_examples=3)

    demo_text = "Example Retrieval Demo\n" + "="*25 + "\n\n"
    demo_text += f"Query: '{query_desc}'\n\n"
    demo_text += "Retrieved Examples:\n"
    for i, ex in enumerate(retrieved, 1):
        demo_text += f"\n{i}. {ex.id} ({ex.domain})\n"
        demo_text += f"   Similarity reason:\n"
        if i == 1:
            demo_text += "   - Most similar domain\n"
        elif ex.id in hubs:
            demo_text += "   - Hub (connects domains)\n"
        elif ex.id in bridges:
            demo_text += "   - Bridge (cross-domain)\n"
        else:
            demo_text += "   - Same community\n"

    ax5.text(0.1, 0.9, demo_text, transform=ax5.transAxes,
            fontsize=11, verticalalignment='top', family='monospace')

    plt.suptitle("Graph-based RAG System: Knowledge Network Analysis",
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('outputs/knowledge_network_detailed.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("Detailed visualization saved to outputs/knowledge_network_detailed.png")

    # Print edge details
    print("\n" + "="*50)
    print("Edge Connection Details:")
    print("="*50)

    edge_list = []
    for u, v in G.edges():
        weight = G[u][v]['weight']
        ex1 = rag.examples[u]
        ex2 = rag.examples[v]
        edge_list.append((weight, u, v, ex1.domain, ex2.domain))

    edge_list.sort(reverse=True)

    print(f"\n{'Weight':<8} {'Node 1':<12} {'Node 2':<12} {'Domain 1':<20} {'Domain 2':<20}")
    print("-"*80)

    for weight, u, v, d1, d2 in edge_list[:10]:
        print(f"{weight:<8.3f} {u:<12} {v:<12} {d1:<20} {d2:<20}")

    return rag


if __name__ == "__main__":
    print("Creating detailed knowledge network visualization...")
    rag = create_detailed_visualization()

    print("\n" + "="*50)
    print("Example Sources Summary:")
    print("="*50)

    print("\nOriginal Examples (Hardcoded in create_knowledge_base()):")
    print("1. Asia - Medical diagnosis (from Lauritzen & Spiegelhalter 1988)")
    print("2. ALARM - ICU monitoring (simplified from Beinlich et al. 1989)")
    print("3. Sachs - Protein signaling (from Sachs et al. 2005)")
    print("4. Insurance - Risk assessment (synthetic example)")
    print("5. Weather - Meteorology (synthetic example)")
    print("6. Gene Regulatory - Biology genetics (synthetic example)")
    print("7. Economics - Economic indicators (synthetic example)")

    print("\nThese examples form the knowledge base that enables:")
    print("• Domain-aware few-shot learning")
    print("• Cross-domain knowledge transfer via hubs")
    print("• Community-based example selection")
    print("• Adaptive prompt generation based on problem similarity")