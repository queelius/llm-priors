#!/usr/bin/env python3
"""
Visualize the enriched knowledge network with semantic thresholds
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd
from llm_bayes.enhanced_graph_rag import create_enriched_knowledge_base, EnhancedGraphRAG
import warnings
warnings.filterwarnings('ignore')


def visualize_enriched_network():
    """Create comprehensive visualization of enriched network"""

    print("Building enriched knowledge network...")
    rag = create_enriched_knowledge_base()
    rag.build_similarity_network()

    # Get network statistics
    stats = rag.get_network_stats()

    print("\n" + "="*60)
    print("NETWORK STATISTICS")
    print("="*60)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key:25s}: {value:.3f}")
        else:
            print(f"{key:25s}: {value}")

    # Create visualization
    fig = plt.figure(figsize=(24, 16))

    # Main network visualization
    ax1 = plt.subplot(2, 3, (1, 4))

    G = rag.similarity_graph

    # Use different layouts based on network size
    if len(G.nodes()) > 15:
        # Use community-based layout for large networks
        pos = nx.spring_layout(G, k=2, iterations=100, seed=42, weight='weight')
    else:
        pos = nx.spring_layout(G, k=3, iterations=50, seed=42)

    # Color map for domains
    domain_colors = {
        'medical_diagnosis': '#FF6B6B',
        'medical_chronic': '#FF8888',
        'medical_cardiac': '#FFAAAA',
        'biology_genetics': '#4ECDC4',
        'biology_cellular': '#5ED4CB',
        'biology_ecology': '#6EDBD2',
        'finance_markets': '#FFE66D',
        'finance_banking': '#FFEA80',
        'business_operations': '#FFF0A0',
        'technology_security': '#95E1D3',
        'technology_software': '#A5E8DA',
        'engineering_electrical': '#B5EFE1',
        'environment_climate': '#C8A8E8',
        'environment_pollution': '#D0B8F0',
        'environment_hydrology': '#D8C8F8',
        'social_networks': '#FFC3A0',
        'social_education': '#FFD3B0',
        'social_criminology': '#FFE3C0',
        'agriculture': '#B4E7CE',
        'transportation': '#F0B27A'
    }

    # Node colors and sizes
    node_colors = []
    node_labels = {}
    for node in G.nodes():
        ex = rag.examples[node]
        node_colors.append(domain_colors.get(ex.domain, '#CCCCCC'))
        # Shortened labels
        node_labels[node] = node.replace('_', '\n')[:12]

    # Edge styles based on similarity strength
    edge_styles = []
    edge_colors = []
    edge_widths = []

    for u, v, data in G.edges(data=True):
        weight = data['weight']
        if data.get('is_strong', False):
            edge_styles.append('-')
            edge_colors.append('darkgreen')
            edge_widths.append(weight * 4)
        elif weight > 0.5:
            edge_styles.append('-')
            edge_colors.append('gray')
            edge_widths.append(weight * 2)
        else:
            edge_styles.append(':')
            edge_colors.append('lightgray')
            edge_widths.append(1)

    # Draw edges
    for (u, v), color, width in zip(G.edges(), edge_colors, edge_widths):
        ax1.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color=color, linewidth=width, alpha=0.6, zorder=1)

    # Calculate node sizes based on centrality
    degree_cent = nx.degree_centrality(G)
    node_sizes = [1500 * degree_cent.get(node, 0.1) + 500 for node in G.nodes()]

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                          node_size=node_sizes, alpha=0.9,
                          edgecolors='black', linewidths=1.5, ax=ax1)

    # Draw labels
    nx.draw_networkx_labels(G, pos, node_labels, font_size=7,
                           font_weight='bold', ax=ax1)

    ax1.set_title(f"Enriched Knowledge Network ({len(G.nodes())} nodes, {len(G.edges())} edges)\n"
                 f"Green=Strong similarity (>{rag.strong_similarity}), Gray=Medium, Dotted=Weak",
                 fontsize=12, fontweight='bold')
    ax1.axis('off')

    # Community visualization
    ax2 = plt.subplot(2, 3, 2)

    if rag.communities:
        # Create community graph
        community_graph = nx.Graph()
        community_nodes = {}

        for node, comm in rag.communities.items():
            if comm not in community_nodes:
                community_nodes[comm] = []
            community_nodes[comm].append(node)

        # Add community nodes
        for comm in community_nodes:
            community_graph.add_node(comm)

        # Add edges between communities
        for u, v in G.edges():
            comm_u = rag.communities[u]
            comm_v = rag.communities[v]
            if comm_u != comm_v:
                if community_graph.has_edge(comm_u, comm_v):
                    community_graph[comm_u][comm_v]['weight'] += 1
                else:
                    community_graph.add_edge(comm_u, comm_v, weight=1)

        # Draw community graph
        comm_pos = nx.spring_layout(community_graph, k=2, iterations=50)

        # Node sizes based on community size
        comm_sizes = [len(community_nodes[c]) * 500 for c in community_graph.nodes()]

        nx.draw_networkx_nodes(community_graph, comm_pos,
                             node_size=comm_sizes, alpha=0.7,
                             node_color=range(len(community_graph.nodes())),
                             cmap='Set3', ax=ax2)

        # Draw edges with width based on inter-community connections
        for u, v, data in community_graph.edges(data=True):
            weight = data['weight']
            ax2.plot([comm_pos[u][0], comm_pos[v][0]],
                    [comm_pos[u][1], comm_pos[v][1]],
                    'k-', linewidth=weight/2, alpha=0.5)

        # Labels showing community composition
        comm_labels = {}
        for comm, nodes in community_nodes.items():
            domains = [rag.examples[n].domain.split('_')[0] for n in nodes]
            domain_counts = pd.Series(domains).value_counts()
            comm_labels[comm] = f"C{comm}\n{domain_counts.index[0]}\n({len(nodes)} nodes)"

        nx.draw_networkx_labels(community_graph, comm_pos, comm_labels,
                              font_size=9, font_weight='bold', ax=ax2)

        ax2.set_title(f"Community Structure ({len(community_nodes)} communities)",
                     fontweight='bold')
    else:
        ax2.text(0.5, 0.5, "No communities detected", ha='center', va='center')
        ax2.set_title("Community Structure", fontweight='bold')

    ax2.axis('off')

    # Similarity distribution
    ax3 = plt.subplot(2, 3, 3)

    weights = [data['weight'] for _, _, data in G.edges(data=True)]
    if weights:
        ax3.hist(weights, bins=30, edgecolor='black', alpha=0.7)
        ax3.axvline(rag.min_similarity, color='red', linestyle='--',
                   label=f'Min threshold ({rag.min_similarity})')
        ax3.axvline(rag.strong_similarity, color='green', linestyle='--',
                   label=f'Strong threshold ({rag.strong_similarity})')
        ax3.set_xlabel('Similarity Score')
        ax3.set_ylabel('Number of Edges')
        ax3.set_title('Edge Similarity Distribution', fontweight='bold')
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)

    # Domain distribution
    ax4 = plt.subplot(2, 3, 5)

    domains = [rag.examples[node].domain for node in G.nodes()]
    domain_counts = pd.Series(domains).value_counts()

    # Group by main domain category
    main_domains = {}
    for domain, count in domain_counts.items():
        main = domain.split('_')[0]
        main_domains[main] = main_domains.get(main, 0) + count

    colors = plt.cm.Set3(np.linspace(0, 1, len(main_domains)))
    ax4.bar(range(len(main_domains)), list(main_domains.values()),
           color=colors, edgecolor='black', linewidth=1)
    ax4.set_xticks(range(len(main_domains)))
    ax4.set_xticklabels(list(main_domains.keys()), rotation=45, ha='right')
    ax4.set_ylabel('Number of Examples')
    ax4.set_title('Examples by Domain Category', fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)

    # Top connections table
    ax5 = plt.subplot(2, 3, 6)
    ax5.axis('off')

    # Get top connections
    edge_list = []
    for u, v, data in G.edges(data=True):
        edge_list.append((data['weight'], u, v,
                         rag.examples[u].domain.split('_')[0],
                         rag.examples[v].domain.split('_')[0]))

    edge_list.sort(reverse=True)

    table_text = "Top 10 Strongest Connections\n" + "="*40 + "\n\n"
    table_text += f"{'Score':<7} {'Example 1':<12} {'Example 2':<12} {'Domain':<10}\n"
    table_text += "-"*40 + "\n"

    for weight, u, v, d1, d2 in edge_list[:10]:
        cross = "✓" if d1 != d2 else ""
        table_text += f"{weight:.3f}  {u[:10]:<12} {v[:10]:<12} {d1[:4]}-{d2[:4]} {cross}\n"

    table_text += "\n✓ = Cross-domain connection"

    ax5.text(0.05, 0.95, table_text, transform=ax5.transAxes,
            fontsize=10, verticalalignment='top', family='monospace')

    plt.suptitle("Enhanced Knowledge Network with Semantic Similarity Thresholds",
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/enriched_network.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"\nVisualization saved to outputs/enriched_network.png")

    # Analyze network properties
    print("\n" + "="*60)
    print("NETWORK ANALYSIS")
    print("="*60)

    # Check connectivity
    if nx.is_connected(G):
        print("✓ Network is fully connected")
        diameter = nx.diameter(G)
        print(f"  Network diameter: {diameter}")
    else:
        components = list(nx.connected_components(G))
        print(f"⚠ Network has {len(components)} disconnected components")
        for i, comp in enumerate(components):
            if len(comp) > 1:
                domains = set(rag.examples[n].domain.split('_')[0] for n in comp)
                print(f"  Component {i+1}: {len(comp)} nodes, domains: {domains}")

    # Identify key nodes
    print("\n📍 Key Nodes:")

    # Hubs (high degree)
    degree_cent = nx.degree_centrality(G)
    top_hubs = sorted(degree_cent.items(), key=lambda x: x[1], reverse=True)[:5]
    print("\nHubs (most connected):")
    for node, cent in top_hubs:
        domain = rag.examples[node].domain
        print(f"  • {node:15s} ({domain:20s}): {G.degree(node)} connections")

    # Bridges (high betweenness)
    if len(G.nodes()) > 2:
        between_cent = nx.betweenness_centrality(G)
        top_bridges = sorted(between_cent.items(), key=lambda x: x[1], reverse=True)[:5]
        print("\nBridges (connect communities):")
        for node, cent in top_bridges:
            if cent > 0:
                domain = rag.examples[node].domain
                print(f"  • {node:15s} ({domain:20s}): betweenness={cent:.3f}")

    return rag


if __name__ == "__main__":
    print("="*60)
    print("ENHANCED KNOWLEDGE NETWORK VISUALIZATION")
    print("="*60)

    rag = visualize_enriched_network()

    print("\n" + "="*60)
    print("KEY FEATURES OF ENHANCED SYSTEM")
    print("="*60)

    print("\n1. SEMANTIC SIMILARITY THRESHOLDS:")
    print(f"   • Minimum similarity: {rag.min_similarity} (no edge below this)")
    print(f"   • Strong similarity: {rag.strong_similarity} (strong connections)")
    print("   • Uses 70% semantic + 30% structural similarity")

    print("\n2. RICH KNOWLEDGE BASE:")
    print(f"   • {len(rag.examples)} diverse examples")
    print("   • 10+ different domain categories")
    print("   • Covers medical, biological, financial, environmental, social domains")

    print("\n3. NETWORK PROPERTIES:")
    stats = rag.get_network_stats()
    if 'n_strong_edges' in stats:
        print(f"   • {stats['n_strong_edges']} strong connections ({stats['pct_strong_edges']:.1f}% of edges)")
    if 'avg_similarity' in stats:
        print(f"   • Average similarity: {stats['avg_similarity']:.3f}")
    if 'n_communities' in stats:
        print(f"   • {stats['n_communities']} detected communities")

    print("\n4. ADAPTIVE RETRIEVAL:")
    print("   • Retrieves examples based on semantic similarity")
    print("   • Prioritizes strong connections")
    print("   • Considers community membership")
    print("   • Leverages hub and bridge nodes for cross-domain learning")