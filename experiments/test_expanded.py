#!/usr/bin/env python3
"""Quick test of expanded benchmarks"""

from llm_bayes.expanded_benchmarks import get_expanded_benchmark_networks

print('Testing expanded benchmarks...')
try:
    nets = get_expanded_benchmark_networks()
    print(f'✓ Successfully loaded {len(nets)} networks')

    # Show size distribution
    sizes = [(n, len(m.nodes()), len(m.edges())) for n,(m,d) in nets.items()]
    small = sum(1 for _,n,_ in sizes if n<10)
    medium = sum(1 for _,n,_ in sizes if 10<=n<20)
    large = sum(1 for _,n,_ in sizes if n>=20)

    print(f'Size distribution:')
    print(f'  Small (<10 nodes): {small}')
    print(f'  Medium (10-20): {medium}')
    print(f'  Large (20+): {large}')

    # Show first 5 networks
    print('\nFirst 5 networks:')
    for name, nodes, edges in sizes[:5]:
        print(f'  {name}: {nodes} nodes, {edges} edges')

except Exception as e:
    print(f'✗ Error: {e}')
    import traceback
    traceback.print_exc()