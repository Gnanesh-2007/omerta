import os
import json
import matplotlib.pyplot as plt
import networkx as nx
from collections import Counter

# ============================================================
# OMERTA - CAMERA TRANSITION NETWORK VISUALIZER
# Generates topological camera graph and vehicle flow heatmap
# ============================================================

BASE_DIR = os.getcwd()
JOURNEYS_JSON = os.path.join(BASE_DIR, "vehicle_journeys.json")
OUTPUT_PLOT = os.path.join(BASE_DIR, "camera_transition_network.png")


def plot_camera_network():
    if not os.path.exists(JOURNEYS_JSON):
        print("Error: Journeys JSON not found.")
        return

    with open(JOURNEYS_JSON, "r", encoding="utf-8") as f:
        journeys = json.load(f)

    # Build transition counts between adjacent cameras
    transitions = Counter()
    camera_counts = Counter()

    for j in journeys.values():
        timeline = j["timeline"]
        for i in range(len(timeline)):
            cam1 = timeline[i]["camera_key"]
            camera_counts[cam1] += 1
            if i + 1 < len(timeline):
                cam2 = timeline[i + 1]["camera_key"]
                if cam1 != cam2:
                    transitions[(cam1, cam2)] += 1

    # Create NetworkX directed graph
    G = nx.DiGraph()

    for (c1, c2), weight in transitions.items():
        G.add_edge(c1, c2, weight=weight)

    plt.figure(figsize=(14, 10), facecolor="#0b1120")
    ax = plt.gca()
    ax.set_facecolor("#0b1120")

    # Layout
    pos = nx.spring_layout(G, k=0.85, seed=42)

    # Node sizes based on vehicle traffic volume
    node_sizes = [max(400, camera_counts[n] * 25) for n in G.nodes()]

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos, node_size=node_sizes, node_color="#0284c7", edgecolors="#38bdf8", linewidths=2.0, alpha=0.9
    )

    # Edge widths based on transition frequency
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(edge_weights) if edge_weights else 1
    edge_widths = [max(1.0, (w / max_w) * 4.5) for w in edge_weights]

    # Draw edges with curved arrows
    nx.draw_networkx_edges(
        G, pos, width=edge_widths, edge_color="#f59e0b", arrowsize=14, arrowstyle="-|>",
        connectionstyle="arc3,rad=0.15", alpha=0.75
    )

    # Draw labels
    nx.draw_networkx_labels(
        G, pos, font_size=9, font_color="#f8fafc", font_weight="bold", font_family="sans-serif"
    )

    plt.title("OMERTA - Multi-Camera Surveillance Network Topology & Vehicle Flow", color="#f8fafc", fontsize=16, pad=20, weight="bold")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(OUTPUT_PLOT, dpi=200, bbox_inches="tight", facecolor=plt.gcf().get_facecolor())
    plt.close()

    print(f"Network topology map saved: {OUTPUT_PLOT}")


if __name__ == "__main__":
    plot_camera_network()
