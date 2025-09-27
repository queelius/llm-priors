#!/usr/bin/env python3
"""Debug network loading issues"""

from llm_bayes.expanded_benchmarks import *
import traceback

networks_to_test = [
    ('asia', load_asia_network),
    ('water', load_water_network),
    ('student', load_student_network),
    ('marketing', load_marketing_network),
    ('traffic', load_traffic_network),
    ('alarm', load_alarm_network),
    ('insurance', load_insurance_network),
    ('child', load_child_network),
    ('hailfinder', load_hailfinder_network),
    ('pathfinder', load_pathfinder_network),
    ('win95pts', load_win95pts_network),
    ('barley', load_barley_network),
    ('mildew', load_mildew_network),
    ('water_extended', load_water_extended),
    ('finance', load_finance_network),
    ('ecology', load_ecology_network),
    ('manufacturing', load_manufacturing_network),
    ('energy', load_energy_network),
    ('healthcare', load_healthcare_network),
    ('transportation', load_transportation_network),
    ('cybersecurity', load_cybersecurity_network),
    ('supply_chain', load_supply_chain_network),
    ('climate', load_climate_network),
    ('education', load_education_network),
    ('social', load_social_network),
]

print("Testing individual networks:")
print("-" * 40)

working = []
broken = []

for name, loader in networks_to_test:
    try:
        model, data = loader()
        print(f"✓ {name}: {len(model.nodes())} nodes, {len(model.edges())} edges")
        working.append(name)
    except Exception as e:
        print(f"✗ {name}: {str(e)[:50]}...")
        broken.append((name, e))

print(f"\nSummary: {len(working)}/{len(networks_to_test)} working")

if broken:
    print("\nBroken networks detail:")
    for name, error in broken:
        print(f"\n{name}:")
        print(f"  Error: {error}")