"""
Enhanced Graph-based RAG with semantic similarity thresholds and rich knowledge base
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import List, Tuple, Dict, Optional, Set
from dataclasses import dataclass
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import community as community_louvain
import pickle
from pathlib import Path
from llm_bayes.graph_rag_system import BNExample


class EnhancedGraphRAG:
    """
    Enhanced Graph-based RAG with semantic similarity thresholds
    """

    def __init__(self,
                 min_similarity: float = 0.7,
                 strong_similarity: float = 0.8,
                 use_embeddings: bool = True):
        """
        Args:
            min_similarity: Minimum similarity for any edge (default 0.7)
            strong_similarity: Threshold for strong connections (default 0.8)
            use_embeddings: Use embeddings (Ollama or sentence-transformers) vs TF-IDF
        """
        self.examples: Dict[str, BNExample] = {}
        self.similarity_graph = nx.Graph()
        self.communities = {}
        self.embeddings = {}

        # Similarity thresholds
        self.min_similarity = min_similarity
        self.strong_similarity = strong_similarity

        # Use better embeddings if available
        self.use_embeddings = use_embeddings
        self.ollama_url = "http://192.168.0.225:11434"
        self.embedding_model = "nomic-embed-text"

        if use_embeddings:
            # Try Ollama embeddings first
            try:
                import requests
                test_response = requests.post(
                    f"{self.ollama_url}/api/embeddings",
                    json={"model": self.embedding_model, "prompt": "test"},
                    timeout=5
                )
                if test_response.status_code == 200:
                    print(f"Using Ollama embeddings ({self.embedding_model} - 768 dimensions)")
                    self.use_ollama = True
                    self.encoder = None
                else:
                    raise Exception("Ollama not available")
            except:
                # Fall back to sentence transformers
                try:
                    from sentence_transformers import SentenceTransformer
                    self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
                    print("Using sentence embeddings (all-MiniLM-L6-v2 - 384 dimensions)")
                    self.use_ollama = False
                except:
                    print("Falling back to TF-IDF")
                    self.use_embeddings = False
                    self.use_ollama = False
                    self.vectorizer = TfidfVectorizer(max_features=200, ngram_range=(1,2))
        else:
            self.use_ollama = False
            self.vectorizer = TfidfVectorizer(max_features=200, ngram_range=(1,2))

    def _get_embedding(self, text: str):
        """Get embedding for text using Ollama or fallback"""
        if self.use_ollama:
            import requests
            response = requests.post(
                f"{self.ollama_url}/api/embeddings",
                json={"model": self.embedding_model, "prompt": text}
            )
            if response.status_code == 200:
                return np.array(response.json()["embedding"])
            else:
                raise Exception(f"Ollama embedding failed: {response.status_code}")
        elif self.encoder:
            return self.encoder.encode([text])[0]
        else:
            raise Exception("No embedding method available")

    def add_example(self, example: BNExample):
        """Add example to knowledge base"""
        self.examples[example.id] = example

    def compute_semantic_similarity(self, ex1: BNExample, ex2: BNExample) -> float:
        """
        Compute semantic similarity between two examples
        """
        # Create rich text representations
        text1 = f"{ex1.domain} {ex1.description} {' '.join(ex1.variables)}"
        text2 = f"{ex2.domain} {ex2.description} {' '.join(ex2.variables)}"

        if self.use_embeddings:
            # Use embeddings (Ollama or sentence-transformers)
            emb1 = self._get_embedding(text1).reshape(1, -1)
            emb2 = self._get_embedding(text2).reshape(1, -1)
            similarity = cosine_similarity(emb1, emb2)[0][0]
        else:
            # Use TF-IDF
            try:
                tfidf = self.vectorizer.fit_transform([text1, text2])
                similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            except:
                similarity = 0.0

        return similarity

    def compute_structural_similarity(self, ex1: BNExample, ex2: BNExample) -> float:
        """
        Compute structural similarity based on graph properties
        """
        similarities = []

        # Density similarity
        if 'density' in ex1.characteristics and 'density' in ex2.characteristics:
            d1 = ex1.characteristics['density']
            d2 = ex2.characteristics['density']
            density_sim = 1 - abs(d1 - d2) / max(0.001, max(d1, d2))
            similarities.append(density_sim)

        # Size similarity
        size_ratio = min(len(ex1.variables), len(ex2.variables)) / max(len(ex1.variables), len(ex2.variables))
        similarities.append(size_ratio)

        # Edge count similarity
        edge_ratio = min(len(ex1.edges), len(ex2.edges)) / max(1, max(len(ex1.edges), len(ex2.edges)))
        similarities.append(edge_ratio)

        # Variable overlap (if same domain)
        if ex1.domain == ex2.domain:
            var_overlap = len(set(ex1.variables) & set(ex2.variables)) / len(set(ex1.variables) | set(ex2.variables))
            similarities.append(var_overlap * 2)  # Weight domain-specific overlap higher

        return np.mean(similarities) if similarities else 0.0

    def build_similarity_network(self):
        """
        Build network with similarity thresholds
        """
        self.similarity_graph.clear()

        # Add all nodes
        for ex_id in self.examples:
            self.similarity_graph.add_node(ex_id)

        # Store embeddings for retrieval
        if self.use_embeddings:
            for ex_id, ex in self.examples.items():
                text = f"{ex.domain} {ex.description} {' '.join(ex.variables)}"
                self.embeddings[ex_id] = self._get_embedding(text)

        # Compute pairwise similarities
        ex_ids = list(self.examples.keys())
        n = len(ex_ids)

        edge_count = 0
        strong_edge_count = 0

        for i in range(n):
            for j in range(i+1, n):
                ex1 = self.examples[ex_ids[i]]
                ex2 = self.examples[ex_ids[j]]

                # Compute combined similarity
                semantic_sim = self.compute_semantic_similarity(ex1, ex2)
                structural_sim = self.compute_structural_similarity(ex1, ex2)

                # Weighted combination (semantic more important)
                total_similarity = 0.7 * semantic_sim + 0.3 * structural_sim

                # Apply threshold
                if total_similarity >= self.min_similarity:
                    self.similarity_graph.add_edge(
                        ex_ids[i], ex_ids[j],
                        weight=total_similarity,
                        semantic=semantic_sim,
                        structural=structural_sim,
                        is_strong=(total_similarity >= self.strong_similarity)
                    )
                    edge_count += 1

                    if total_similarity >= self.strong_similarity:
                        strong_edge_count += 1

        print(f"Built network: {n} nodes, {edge_count} edges ({strong_edge_count} strong)")

        # Detect communities
        if edge_count > 0:
            self.detect_communities()

    def detect_communities(self):
        """Detect communities with consideration for strong edges"""
        if len(self.similarity_graph.nodes()) > 1:
            # Weight strong edges higher for community detection
            G_weighted = self.similarity_graph.copy()
            for u, v, data in G_weighted.edges(data=True):
                if data.get('is_strong', False):
                    G_weighted[u][v]['weight'] = data['weight'] * 2

            # Detect communities
            self.communities = community_louvain.best_partition(G_weighted)

            # Analyze communities
            community_stats = {}
            for node, comm in self.communities.items():
                if comm not in community_stats:
                    community_stats[comm] = {'nodes': [], 'domains': []}
                community_stats[comm]['nodes'].append(node)
                community_stats[comm]['domains'].append(self.examples[node].domain)

            print(f"\nDetected {len(community_stats)} communities:")
            for comm, stats in community_stats.items():
                domain_counts = pd.Series(stats['domains']).value_counts().to_dict()
                print(f"  Community {comm}: {len(stats['nodes'])} nodes, domains: {domain_counts}")

    def get_network_stats(self) -> Dict:
        """Get detailed network statistics"""
        G = self.similarity_graph

        if len(G.nodes()) == 0:
            return {}

        # Basic stats
        stats = {
            'n_nodes': len(G.nodes()),
            'n_edges': len(G.edges()),
            'density': nx.density(G),
            'n_communities': len(set(self.communities.values())) if self.communities else 1
        }

        # Edge weight distribution
        weights = [d['weight'] for _, _, d in G.edges(data=True)]
        if weights:
            stats['avg_similarity'] = np.mean(weights)
            stats['min_similarity'] = np.min(weights)
            stats['max_similarity'] = np.max(weights)

            strong_edges = [w for w in weights if w >= self.strong_similarity]
            stats['n_strong_edges'] = len(strong_edges)
            stats['pct_strong_edges'] = len(strong_edges) / len(weights) * 100

        # Connected components
        components = list(nx.connected_components(G))
        stats['n_components'] = len(components)
        stats['largest_component'] = max(len(c) for c in components) if components else 0

        # Centrality measures
        if len(G.nodes()) > 2:
            degree_cent = nx.degree_centrality(G)
            between_cent = nx.betweenness_centrality(G)

            stats['most_central'] = max(degree_cent, key=degree_cent.get)
            stats['most_bridge'] = max(between_cent, key=between_cent.get)

        return stats

    def identify_hubs(self, top_k: int = 3) -> List[str]:
        """Identify hub nodes (high degree centrality)"""
        if not self.similarity_graph or len(self.similarity_graph.nodes()) == 0:
            return []

        degree = dict(self.similarity_graph.degree())
        sorted_nodes = sorted(degree.items(), key=lambda x: x[1], reverse=True)
        return [node for node, _ in sorted_nodes[:top_k]]

    def identify_bridges(self) -> List[str]:
        """Identify bridge nodes (high betweenness centrality)"""
        if not self.similarity_graph or len(self.similarity_graph.nodes()) < 3:
            return []

        try:
            between_cent = nx.betweenness_centrality(self.similarity_graph)
            # Filter nodes with non-zero betweenness
            bridges = [node for node, cent in between_cent.items() if cent > 0]
            # Sort by betweenness
            bridges.sort(key=lambda x: between_cent[x], reverse=True)
            return bridges[:5]  # Return top 5 bridges
        except:
            return []

    def retrieve_examples(self, query_description: str,
                         query_variables: List[str] = None,
                         n_examples: int = 3) -> List[BNExample]:
        """
        Retrieve relevant examples using graph topology and semantic similarity
        """
        if not self.similarity_graph or len(self.similarity_graph.nodes()) == 0:
            # Return random examples if no graph
            return list(self.examples.values())[:n_examples]

        # Compute query embedding
        query_text = query_description
        if query_variables:
            query_text += " " + " ".join(query_variables)

        if self.use_embeddings:
            query_emb = self._get_embedding(query_text).reshape(1, -1)

            # Find most similar examples
            similarities = {}
            for ex_id, emb in self.embeddings.items():
                sim = cosine_similarity(query_emb, emb.reshape(1, -1))[0][0]
                similarities[ex_id] = sim

            # Sort by similarity
            sorted_examples = sorted(similarities.items(), key=lambda x: x[1], reverse=True)

            # Get top examples that are connected in the graph
            selected = []
            selected_ids = set()

            # First, add the most similar example if it's connected
            for ex_id, sim in sorted_examples:
                if self.similarity_graph.degree(ex_id) > 0:  # Has connections
                    selected.append(self.examples[ex_id])
                    selected_ids.add(ex_id)
                    break

            # Then add neighbors of selected nodes
            if selected_ids:
                for node_id in list(selected_ids):
                    if len(selected) >= n_examples:
                        break
                    # Add neighbors
                    neighbors = list(self.similarity_graph.neighbors(node_id))
                    neighbors_by_weight = []
                    for n in neighbors:
                        if n not in selected_ids:
                            weight = self.similarity_graph[node_id][n]['weight']
                            neighbors_by_weight.append((n, weight))

                    # Sort neighbors by edge weight
                    neighbors_by_weight.sort(key=lambda x: x[1], reverse=True)

                    for n_id, _ in neighbors_by_weight:
                        if len(selected) >= n_examples:
                            break
                        if n_id not in selected_ids:
                            selected.append(self.examples[n_id])
                            selected_ids.add(n_id)

            # Fill with most similar if needed
            if len(selected) < n_examples:
                for ex_id, _ in sorted_examples:
                    if ex_id not in selected_ids:
                        selected.append(self.examples[ex_id])
                        selected_ids.add(ex_id)
                        if len(selected) >= n_examples:
                            break

            return selected[:n_examples]
        else:
            # Fallback to random selection
            return list(self.examples.values())[:n_examples]


def create_enriched_knowledge_base() -> EnhancedGraphRAG:
    """
    Create a much richer knowledge base with diverse examples
    """
    rag = EnhancedGraphRAG(min_similarity=0.7, strong_similarity=0.8)

    # Medical/Health domain examples
    examples = [
        BNExample(
            id="asia",
            domain="medical_diagnosis",
            description="Lung disease diagnosis with smoking, tuberculosis, and cancer risk factors",
            variables=["asia", "smoke", "tub", "lung", "bronc", "either", "xray", "dysp"],
            edges=[("asia", "tub"), ("smoke", "lung"), ("smoke", "bronc"),
                   ("tub", "either"), ("lung", "either"), ("either", "xray"),
                   ("either", "dysp"), ("bronc", "dysp")],
            characteristics={"density": 0.143, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="covid",
            domain="medical_diagnosis",
            description="COVID-19 diagnosis with symptoms, exposure, and test results",
            variables=["exposure", "age", "vaccination", "infected", "fever", "cough", "anosmia", "pcr_test", "severity"],
            edges=[("exposure", "infected"), ("vaccination", "infected"), ("infected", "fever"),
                   ("infected", "cough"), ("infected", "anosmia"), ("infected", "pcr_test"),
                   ("age", "severity"), ("infected", "severity")],
            characteristics={"density": 0.111, "avg_degree": 1.78},
            performance={}
        ),

        BNExample(
            id="diabetes",
            domain="medical_chronic",
            description="Diabetes risk and complications network",
            variables=["genetics", "obesity", "diet", "exercise", "diabetes", "neuropathy", "retinopathy", "kidney_disease"],
            edges=[("genetics", "diabetes"), ("obesity", "diabetes"), ("diet", "obesity"),
                   ("exercise", "obesity"), ("diabetes", "neuropathy"), ("diabetes", "retinopathy"),
                   ("diabetes", "kidney_disease")],
            characteristics={"density": 0.125, "avg_degree": 1.75},
            performance={}
        ),

        BNExample(
            id="heart",
            domain="medical_cardiac",
            description="Cardiovascular disease risk network",
            variables=["age", "cholesterol", "blood_pressure", "smoking", "exercise", "heart_disease", "stroke", "mortality"],
            edges=[("age", "blood_pressure"), ("age", "cholesterol"), ("smoking", "blood_pressure"),
                   ("cholesterol", "heart_disease"), ("blood_pressure", "heart_disease"),
                   ("blood_pressure", "stroke"), ("heart_disease", "mortality"), ("stroke", "mortality")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        # Biology/Genetics examples
        BNExample(
            id="gene_expression",
            domain="biology_genetics",
            description="Gene regulatory network with transcription factors and target genes",
            variables=["TF1", "TF2", "TF3", "Gene1", "Gene2", "Gene3", "Protein1", "Protein2", "Phenotype"],
            edges=[("TF1", "Gene1"), ("TF1", "Gene2"), ("TF2", "Gene2"), ("TF3", "Gene3"),
                   ("Gene1", "Protein1"), ("Gene2", "Protein2"), ("Gene3", "Protein2"),
                   ("Protein1", "Phenotype"), ("Protein2", "Phenotype")],
            characteristics={"density": 0.111, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="cell_signaling",
            domain="biology_cellular",
            description="Cell signaling cascade with receptors and downstream effects",
            variables=["Ligand", "Receptor", "G_protein", "cAMP", "PKA", "CREB", "Gene_expression", "Cell_growth"],
            edges=[("Ligand", "Receptor"), ("Receptor", "G_protein"), ("G_protein", "cAMP"),
                   ("cAMP", "PKA"), ("PKA", "CREB"), ("CREB", "Gene_expression"),
                   ("Gene_expression", "Cell_growth")],
            characteristics={"density": 0.125, "avg_degree": 1.75},
            performance={}
        ),

        BNExample(
            id="ecology",
            domain="biology_ecology",
            description="Ecological food web and population dynamics",
            variables=["sunlight", "plants", "herbivores", "carnivores", "decomposers", "soil_nutrients"],
            edges=[("sunlight", "plants"), ("plants", "herbivores"), ("herbivores", "carnivores"),
                   ("plants", "decomposers"), ("herbivores", "decomposers"), ("carnivores", "decomposers"),
                   ("decomposers", "soil_nutrients"), ("soil_nutrients", "plants")],
            characteristics={"density": 0.267, "avg_degree": 2.67},
            performance={}
        ),

        # Finance/Economics examples
        BNExample(
            id="stock_market",
            domain="finance_markets",
            description="Stock market factors and price movements",
            variables=["GDP", "interest_rate", "inflation", "earnings", "sentiment", "volatility", "stock_price", "volume"],
            edges=[("GDP", "earnings"), ("interest_rate", "stock_price"), ("inflation", "interest_rate"),
                   ("earnings", "stock_price"), ("sentiment", "stock_price"), ("sentiment", "volume"),
                   ("volatility", "volume"), ("stock_price", "volatility")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="credit_risk",
            domain="finance_banking",
            description="Credit risk assessment for loan approval",
            variables=["income", "credit_history", "employment", "debt_ratio", "collateral", "default_risk", "loan_approval", "interest_rate"],
            edges=[("income", "debt_ratio"), ("income", "default_risk"), ("credit_history", "default_risk"),
                   ("employment", "default_risk"), ("debt_ratio", "default_risk"), ("collateral", "default_risk"),
                   ("default_risk", "loan_approval"), ("default_risk", "interest_rate")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="supply_chain",
            domain="business_operations",
            description="Supply chain and inventory management",
            variables=["demand", "lead_time", "supplier_reliability", "inventory", "stockout", "ordering_cost", "holding_cost", "total_cost"],
            edges=[("demand", "inventory"), ("lead_time", "inventory"), ("supplier_reliability", "lead_time"),
                   ("inventory", "stockout"), ("inventory", "holding_cost"), ("stockout", "ordering_cost"),
                   ("ordering_cost", "total_cost"), ("holding_cost", "total_cost")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        # Technology/Engineering examples
        BNExample(
            id="network_security",
            domain="technology_security",
            description="Network security threat detection system",
            variables=["firewall", "ids", "user_behavior", "malware", "intrusion", "data_breach", "alert", "response"],
            edges=[("firewall", "intrusion"), ("ids", "intrusion"), ("user_behavior", "malware"),
                   ("malware", "data_breach"), ("intrusion", "data_breach"), ("intrusion", "alert"),
                   ("data_breach", "alert"), ("alert", "response")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="software_quality",
            domain="technology_software",
            description="Software quality and defect prediction",
            variables=["complexity", "code_coverage", "review_quality", "experience", "defects", "testing_effort", "reliability", "maintenance_cost"],
            edges=[("complexity", "defects"), ("code_coverage", "defects"), ("review_quality", "defects"),
                   ("experience", "defects"), ("defects", "reliability"), ("defects", "maintenance_cost"),
                   ("testing_effort", "reliability"), ("reliability", "maintenance_cost")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="power_grid",
            domain="engineering_electrical",
            description="Power grid stability and failure cascade",
            variables=["generation", "transmission", "load", "frequency", "voltage", "stability", "blackout", "recovery_time"],
            edges=[("generation", "frequency"), ("load", "frequency"), ("transmission", "voltage"),
                   ("frequency", "stability"), ("voltage", "stability"), ("stability", "blackout"),
                   ("blackout", "recovery_time"), ("load", "recovery_time")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        # Environmental/Climate examples
        BNExample(
            id="climate_change",
            domain="environment_climate",
            description="Global climate change factors and impacts",
            variables=["greenhouse_gases", "deforestation", "temperature", "sea_level", "ice_melt", "extreme_weather", "biodiversity", "food_security"],
            edges=[("greenhouse_gases", "temperature"), ("deforestation", "greenhouse_gases"), ("temperature", "ice_melt"),
                   ("ice_melt", "sea_level"), ("temperature", "extreme_weather"), ("extreme_weather", "food_security"),
                   ("temperature", "biodiversity"), ("biodiversity", "food_security")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="air_quality",
            domain="environment_pollution",
            description="Urban air quality and health impacts",
            variables=["traffic", "industry", "weather", "pm25", "ozone", "air_quality_index", "respiratory_illness", "hospitalizations"],
            edges=[("traffic", "pm25"), ("industry", "pm25"), ("traffic", "ozone"),
                   ("weather", "ozone"), ("pm25", "air_quality_index"), ("ozone", "air_quality_index"),
                   ("air_quality_index", "respiratory_illness"), ("respiratory_illness", "hospitalizations")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="water_cycle",
            domain="environment_hydrology",
            description="Water cycle and watershed management",
            variables=["precipitation", "evaporation", "runoff", "infiltration", "groundwater", "river_flow", "water_quality", "ecosystem_health"],
            edges=[("precipitation", "runoff"), ("precipitation", "infiltration"), ("evaporation", "precipitation"),
                   ("infiltration", "groundwater"), ("groundwater", "river_flow"), ("runoff", "river_flow"),
                   ("river_flow", "water_quality"), ("water_quality", "ecosystem_health")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        # Social/Psychology examples
        BNExample(
            id="social_media",
            domain="social_networks",
            description="Social media influence and information spread",
            variables=["user_activity", "content_quality", "influencer", "engagement", "virality", "sentiment", "misinformation", "behavior_change"],
            edges=[("user_activity", "engagement"), ("content_quality", "engagement"), ("influencer", "virality"),
                   ("engagement", "virality"), ("virality", "sentiment"), ("virality", "misinformation"),
                   ("sentiment", "behavior_change"), ("misinformation", "behavior_change")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="education",
            domain="social_education",
            description="Educational outcomes and student success factors",
            variables=["socioeconomic", "parent_education", "school_quality", "study_habits", "attendance", "grades", "graduation", "career_success"],
            edges=[("socioeconomic", "school_quality"), ("parent_education", "study_habits"), ("school_quality", "attendance"),
                   ("study_habits", "grades"), ("attendance", "grades"), ("grades", "graduation"),
                   ("graduation", "career_success"), ("socioeconomic", "career_success")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        BNExample(
            id="crime",
            domain="social_criminology",
            description="Crime prediction and prevention factors",
            variables=["poverty", "education", "unemployment", "drug_use", "gang_activity", "crime_rate", "policing", "incarceration"],
            edges=[("poverty", "crime_rate"), ("education", "unemployment"), ("unemployment", "crime_rate"),
                   ("drug_use", "crime_rate"), ("gang_activity", "crime_rate"), ("crime_rate", "policing"),
                   ("policing", "incarceration"), ("crime_rate", "incarceration")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        # Agriculture examples
        BNExample(
            id="crop_yield",
            domain="agriculture",
            description="Crop yield prediction with environmental factors",
            variables=["soil_quality", "rainfall", "temperature", "fertilizer", "pest_pressure", "irrigation", "yield", "profit"],
            edges=[("soil_quality", "yield"), ("rainfall", "irrigation"), ("temperature", "pest_pressure"),
                   ("fertilizer", "yield"), ("pest_pressure", "yield"), ("irrigation", "yield"),
                   ("yield", "profit"), ("fertilizer", "profit")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        ),

        # Transportation examples
        BNExample(
            id="traffic_flow",
            domain="transportation",
            description="Urban traffic flow and congestion",
            variables=["time_of_day", "weather", "accidents", "road_capacity", "traffic_volume", "congestion", "travel_time", "emissions"],
            edges=[("time_of_day", "traffic_volume"), ("weather", "accidents"), ("accidents", "congestion"),
                   ("road_capacity", "congestion"), ("traffic_volume", "congestion"), ("congestion", "travel_time"),
                   ("congestion", "emissions"), ("traffic_volume", "emissions")],
            characteristics={"density": 0.125, "avg_degree": 2.0},
            performance={}
        )
    ]

    # Add all examples
    for ex in examples:
        rag.add_example(ex)

    print(f"Created knowledge base with {len(examples)} examples")
    return rag