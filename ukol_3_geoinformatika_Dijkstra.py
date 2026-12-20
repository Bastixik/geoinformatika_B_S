
#Autoři: Denis Bastián, Natalie Sokalská

"""
Prohlášení: Návrh skriptu a algoritmu byl vytvořen autory 
AI (Claude Opus 5.5) byla použita k pomoci při hledání chyb,
nedostatků a tvorbě grafů

"""

import csv
import math
import os
from collections import defaultdict
from queue import PriorityQueue



# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------



SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))    # Folder where this script is stored
DIR = os.path.dirname(SCRIPT_DIR)                          # Main assignment folder containing the data folder

# Input files: road network with road class and towns
FILE_EDGES = os.path.join(DIR, "ukol3_data", "silnice_class.txt")
FILE_TOWNS = os.path.join(DIR, "ukol3_data", "obce_jtsk_nazev.txt")

# Output folder for the CSV table and route images 
OUT_DIR = os.path.join(SCRIPT_DIR, "vysledky_dijkstra")

# speed [km/h] for each road class
SPEED = {
    1: 130,  # motorway
    2: 110,  # expressway
    3: 90,   # 1st class road
    4: 80,   # 2nd class road
    5: 70,   # 3rd class road
    6: 50,   # other roads
}

# Routes to test as (start town, end town)
# Town names match obce_jtsk_nazev.txt 
ROUTES = [
    ("Vyšší Brod", "Tábor"),
    ("Volary", "Jindřichův Hradec"),
]

# Edge weight variants: key in the edge dict >> label used in output
VARIANTS = {
    "euklid": "Nejkratší Eukleidovská vzdálenost",
    "cas": "Nejmenší čas (bez klikatosti)",
    "cas_kappa": "Nejmenší čas (s klikatostí κ)",
}

# Line colour of each variant in the plots
COLORS = {"euklid": "tab:blue", "cas": "tab:orange", "cas_kappa": "tab:red"}



# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


# Convert a number with a decimal comma to float
def to_float(text):
    return float(text.replace(",", "."))


def load_edges(file_name):
    
    # Load edges and compute all edge weights
    edges = []
    with open(file_name, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
           
            # Split the line into individual values
            values = line.split()
            
            if not values:              # Skip empty lines
                continue
            if len(values) != 8:        # Each row must have exactly 8 values
                raise ValueError(f"Řádek {line_number}: není 8 hodnot, nalezeno {len(values)}")
           
            # Centroid (cx, cy) is not needed; road class, polyline length, start and end point are
            _cx, _cy, trida, l, x1, y1, x2, y2 = (to_float(v) for v in values)
            trida = int(trida)
           
            # Start and end point of the polyline = graph vertices
            p1, p2 = (x1, y1), (x2, y2)

            # Euclidean distance between end points s(u, v)
            s = math.dist(p1, p2)
           
            # Skip loops (start = end) >> they do not belong in the graph
            if s == 0:
                continue
           
            # Sinuosity: polyline length / straight-line distance
            kappa = max(l / s, 1.0)                # kappa = l / s (>= 1)
            
            # speed converted to m/s
            v = SPEED[trida] / 3.6
           
            # Travel time without sinuosity t = l / v, in minutes
            t = l / v / 60
            # Travel time with sinuosity t = kappa * l / v, in minutes
            t_kappa = kappa * l / v / 60

            # Store the edge with all its attributes and weights
            edges.append({
                "u": p1, "v": p2, "trida": trida, "l": l, "s": s, "kappa": kappa,
                "euklid": s, "cas": t, "cas_kappa": t_kappa,
            })
    return edges


def load_towns(file_name):
    #Load towns: x y name
    towns = {}
    with open(file_name, encoding="utf-8") as f:
        for line in f:
            
            # Split only twice so multi word names stay together
            parts = line.split(maxsplit=2)
            if len(parts) == 3:
                towns[parts[2].strip()] = (to_float(parts[0]), to_float(parts[1]))
    return towns


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def points_to_ids(edges):
    """Assign an graph vertex to every unique point."""
    
    ids, coords = {}, []
    for e in edges:
        # Both end points of the edge
        for p in (e["u"], e["v"]):
            # New point -> new vertex ID
            if p not in ids:
                ids[p] = len(coords)
                coords.append(p)
    return ids, coords


def edges_to_graph(edges, ids, weight):
    """Undirected graph G[u][v] = (weight, edge); the lighter of parallel edges is kept"""
   
    G = defaultdict(dict)
    for e in edges:
        u, v, w = ids[e["u"]], ids[e["v"]], e[weight]
        
        # Add the edge only if it is new or lighter than the existing one
        if v not in G[u] or w < G[u][v][0]:
            
            # Store the edge in both directions
            G[u][v] = (w, e)
            G[v][u] = (w, e)
    return G


def nearest_node(point, coords):
    
    # Return the ID of the graph vertex closest to the given point 
    return min(range(len(coords)), key=lambda i: math.dist(point, coords[i]))


# ---------------------------------------------------------------------------
# Dijkstra
# ---------------------------------------------------------------------------
def dijkstra(G, start, end):
    """Return distances d and predecessors p from the start vertex (stops at the target)"""
    
    # Distances from start
    d = defaultdict(lambda: math.inf)
   
    # Predecessors used for path reconstruction
    p = {start: None}
    
    # Distance of the start vertex is 0
    d[start] = 0.0

    # Priority queue ordered by distance
    PQ = PriorityQueue()
    
    # Insert the start vertex
    PQ.put((0.0, start))

    # Repeat until the queue is empty
    while not PQ.empty():
       
        # Take the vertex with the smallest distance
        du, u = PQ.get()

        # Skip outdated queue entries
        if du > d[u]:
            continue
        
        # Stop once the target is reached, its distance is final
        if u == end:
            break

        # Go through all neighbours of u
        for v, (wuv, _edge) in G[u].items():
           
            # Check whether u offers a shorter way to v
            if du + wuv < d[v]:
                
                # Update the distance
                d[v] = du + wuv
               
                # Store the predecessor
                p[v] = u
                
                # Add the neighbour to the queue with its new distance
                PQ.put((d[v], v))
    return d, p


def rec(p, start, end):
    """Backward reconstruction of the path from predecessors"""
    
    # Target was never reached >> no path
    if end not in p:
        return []
    path = []
    
    # Walk back from the target to the start through predecessors
    while end is not None:
        path.append(end)
        end = p[end]
    
    # Reverse so the path goes from start to target
    path.reverse()
    
    # Return the path only if it really begins at the start
    return path if path[0] == start else []


def path_stats(G, path):
    """Summary of the found path (always computed from the same edges)"""
   
    # Edges along the path
    path_edges = [G[a][b][1] for a, b in zip(path, path[1:])]
    
    # Total polyline length [m]
    l = sum(e["l"] for e in path_edges)
    
    # Total Euclidean distance [m]
    s = sum(e["s"] for e in path_edges)
    
    # Values saved to the results table
    return {
        "uzly": len(path),
        "hrany": len(path_edges),
        "delka_km": l / 1000,
        "euklid_km": s / 1000,
        "cas_min": sum(e["cas"] for e in path_edges),
        "cas_kappa_min": sum(e["cas_kappa"] for e in path_edges),
        "kappa_prum": l / s if s else 1.0,
    }


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def plot_route(edges, coords, towns, paths, title, file_name):
    # Plot the road network, the found routes, the towns and the start/end points
    import matplotlib.pyplot as plt

    # New figure
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Draw the road network in grey; higher class roads are thicker
    for e in edges:
        ax.plot([e["u"][0], e["v"][0]], [e["u"][1], e["v"][1]],
                color="lightgray", lw=0.6 + 0.3 * (6 - e["trida"]), zorder=1)

    # Draw the route of each variant, each next line is thinner so all stay visible
    for i, (key, path) in enumerate(paths.items()):
        xs = [coords[n][0] for n in path]
        ys = [coords[n][1] for n in path]
        ax.plot(xs, ys, color=COLORS[key], lw=4.5 - 1.3 * i, label=VARIANTS[key], zorder=2 + i)

    # Draw all towns as black points
    tx = [c[0] for c in towns.values()]
    ty = [c[1] for c in towns.values()]
    ax.scatter(tx, ty, s=8, color="black", zorder=10)
    
    # Mark the start and end of the route with a star
    first = next(iter(paths.values()))
    for n, label in ((first[0], "START"), (first[-1], "CÍL")):
        ax.scatter(*coords[n], s=120, marker="*", color="gold", edgecolor="black", zorder=11)
        ax.annotate(label, coords[n], xytext=(6, 6), textcoords="offset points", weight="bold")

    # Title, equal axis scale, plain coordinates and axis labels
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_xlabel("Y S-JTSK [m]")
    ax.set_ylabel("X S-JTSK [m]")
    
    # Legend and saving the image
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(file_name, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def main():
    # Load data and build one graph for each weight variant
    edges = load_edges(FILE_EDGES)
    towns = load_towns(FILE_TOWNS)
    ids, coords = points_to_ids(edges)
    graphs = {key: edges_to_graph(edges, ids, key) for key in VARIANTS}
   
    # Print the size of the graph
    print(f"Graf: {len(coords)} uzlů, {len(edges)} hran, {len(towns)} obcí\n")

    # Create the output folder and a list for table rows
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []

    # Process each tested route
    for start_name, end_name in ROUTES:
       
        # Snap the start and end towns to the nearest graph vertices
        start = nearest_node(towns[start_name], coords)
        end = nearest_node(towns[end_name], coords)
        route = f"{start_name} -> {end_name}"
        print(f"=== {route}  (uzel {start} -> uzel {end})")

        # Run Dijkstra for every weight variant
        paths = {}
        for key, name in VARIANTS.items():
            G = graphs[key]
            d, p = dijkstra(G, start, end)
            path = rec(p, start, end)
           
            # No path found between the towns
            if not path:
                print(f"  {name}: cesta neexistuje")
                continue
            paths[key] = path
           
            # Compute path statistics and add them to the table
            st = path_stats(G, path)
            rows.append({"cesta": route, "varianta": name, **st})
           
            # Print the result
            print(f"  {name:36s} uzlů {st['uzly']:3d} | délka {st['delka_km']:6.1f} km | "
                  f"eukl. {st['euklid_km']:6.1f} km | čas {st['cas_min']:5.1f} min | "
                  f"čas s κ {st['cas_kappa_min']:5.1f} min | κ {st['kappa_prum']:.3f}")
           
            # Check the requirement of at least 20 vertices
            if st["uzly"] < 20:
                print("    ! cesta má méně než 20 uzlů – zvol vzdálenější obce")

        # Save the image with all variants of this route
        if paths:
            safe = f"{start_name}_{end_name}".replace(" ", "_")
            png = os.path.join(OUT_DIR, f"cesta_{safe}.png")
            try:
                plot_route(edges, coords, towns, paths, route, png)
                print(f"  obrázek: {png}")
            except ImportError:
                print("  (matplotlib není nainstalován – obrázek se nevykreslil)")
        print()

    # Save the results table as CSV
    csv_file = os.path.join(OUT_DIR, "tabulka_vysledku.csv")
    with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.3f}".replace(".", ",") if isinstance(v, float) else v)
                             for k, v in r.items()})
    print(f"Tabulka: {csv_file}")


# Run the program only when the script is started directly
if __name__ == "__main__":
    main()
