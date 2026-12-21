# Autoři: Denis Bastián, Natalie Sokalská

"""
Prohlášení: Návrh skriptu a algoritmu vytvořili autoři. AI (Claude Opus 5.5,
ChatGPT 6.0 Luna) pomohla s hledáním chyb, nedostatků a tvorbou grafů.
Také byla použita k nalezení nejlepšího způsobu zahrnutí penalizace prudkých zatáček.
"""

import csv
import math
import os
from collections import defaultdict
from queue import PriorityQueue


# Settings
SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
EDGE_FILE = os.path.join(SCRIPT_FOLDER, "silnice_class_vysky.txt")
TOWN_FILE = os.path.join(SCRIPT_FOLDER, "obce_jtsk_nazev.txt")
OUTPUT_FOLDER = os.path.join(SCRIPT_FOLDER, "vysledky_dijkstra")

SPEED_BY_CLASS = {
    1: 130,
    2: 110,
    3: 90,
    4: 80,
    5: 70,
    6: 50,
}

ROUTES = [
    ("Horní Planá", "Blatná"),
    ("Volary", "Jindřichův Hradec"),
]

VARIANT_NAMES = {
    "euklid": "Euklidovská vzdálenost",
    "delka": "Délka komunikace",
    "cas": "Čas bez klikatosti",
    "cas_kappa": "Čas s klikatostí úseku κ",
    "dmt": "Délka s penalizací stoupání DMT",
    "zatacky": "Délka s penalizací ostrých zatáček",
}

VARIANT_COLORS = {
    "euklid": "tab:blue",
    "delka": "tab:cyan",
    "cas": "tab:orange",
    "cas_kappa": "tab:red",
    "dmt": "tab:green",
    "zatacky": "tab:purple",
}


# Data loading
def parse_number(text):
    # Convert a number that may use a decimal comma to a float.
    return float(text.replace(",", "."))


# Loading edges
def load_edges(file_name):
    edges = []

    with open(file_name, encoding="utf-8") as source_file:
        for line_number, line in enumerate(source_file, start=1):
            values = line.split()

            if not values or values[0].startswith("#"):
                continue

            # Assign values to variables and convert them to numbers.
            road_class = int(parse_number(values[2]))
            length_m = parse_number(values[3])
            x1 = parse_number(values[4])
            y1 = parse_number(values[5])
            x2 = parse_number(values[6])
            y2 = parse_number(values[7])
            height_start = parse_number(values[8])
            height_end = parse_number(values[9])

            numbers = (length_m, x1, y1, x2, y2, height_start, height_end)

            start_point = (x1, y1)
            end_point = (x2, y2)
            straight_distance_m = math.dist(start_point, end_point)

            if straight_distance_m == 0:
                continue

            # Kappa implementation from provided PDF document
            kappa = max(length_m / straight_distance_m, 1.0)
            speed_m_s = SPEED_BY_CLASS[road_class] / 3.6

            edge = {
                "start": start_point,
                "end": end_point,
                "road_class": road_class,
                "length_m": length_m,
                "straight_m": straight_distance_m,
                "kappa": kappa,
                "height_change_m": height_end - height_start,
                "euklid": straight_distance_m,
                "delka": length_m,
                "cas": length_m / speed_m_s / 60.0,
                "cas_kappa": kappa * length_m / speed_m_s / 60.0,
            }
            edges.append(edge)

    return edges


# Loading towns to assign it a nearest graph node
def load_towns(file_name):
    towns = {}

    with open(file_name, encoding="utf-8") as source_file:
        for line in source_file:
            parts = line.split(maxsplit=2)
            if len(parts) == 3:
                x = parse_number(parts[0])
                y = parse_number(parts[1])
                town_name = parts[2].strip()
                towns[town_name] = (x, y)

    return towns


# Graph construction
def make_node_ids(edges):
    point_to_id = {}
    coordinates = []

    for edge in edges:
        for point in (edge["start"], edge["end"]):
            if point not in point_to_id:
                point_to_id[point] = len(coordinates)
                coordinates.append(point)

    return point_to_id, coordinates


# Assigning edge weights based on the selected variant (DMT, Curves)
def get_edge_weight(edge, variant, reverse_direction=False):
    if variant == "dmt":
        height_change = edge["height_change_m"]
        if reverse_direction:
            height_change = -height_change

        # Each metre climbed adds alpha metres to the route cost.
        alpha = 5.0
        uphill_m = max(0.0, height_change)
        return edge["length_m"] + alpha * uphill_m

    if variant == "zatacky":
        # The turn penalty is calculated later from three consecutive nodes.
        return edge["length_m"]

    return edge[variant]


# Build the graph as a dictionary of dictionaries, where each node ID maps to its neighbors and edge weights.
def build_graph(edges, point_to_id, variant):
    graph = defaultdict(dict)

    for edge in edges:
        start_id = point_to_id[edge["start"]]
        end_id = point_to_id[edge["end"]]

        # Add both travel directions. DMT can have a different cost each way.
        directions = [(start_id, end_id, False), (end_id, start_id, True),]

        for from_id, to_id, reverse_direction in directions:
            weight = get_edge_weight(edge, variant, reverse_direction)

            if to_id not in graph[from_id] or weight < graph[from_id][to_id]["weight"]:
                graph[from_id][to_id] = {
                    "weight": weight,
                    "edge": edge,
                    "reverse": reverse_direction,
                }
    return graph

# Returns the ID of graph node to a town
def find_nearest_node(point, coordinates):
    nearest_id = 0
    shortest_distance = math.inf

    for node_id, node_point in enumerate(coordinates):
        distance = math.dist(point, node_point)
        if distance < shortest_distance:
            shortest_distance = distance
            nearest_id = node_id

    return nearest_id


# Dijkstra algorithm
# Second part of the curve penalties - 90 degree turn adds 200 m, 180 adds 400 m
def get_turn_penalty(previous_point, current_point, next_point):
    if previous_point is None:
        return 0.0

    incoming_x = current_point[0] - previous_point[0]
    incoming_y = current_point[1] - previous_point[1]
    outgoing_x = next_point[0] - current_point[0]
    outgoing_y = next_point[1] - current_point[1]

    incoming_length = math.hypot(incoming_x, incoming_y)
    outgoing_length = math.hypot(outgoing_x, outgoing_y)

    if incoming_length == 0 or outgoing_length == 0:
        return 0.0

    # Dot product divided by both vector lengths gives cosine of the turn angle.
    cosine = (incoming_x * outgoing_x + incoming_y * outgoing_y) / (incoming_length * outgoing_length)
    cosine = max(-1.0, min(1.0, cosine))

    # Convert cosine to angle, then scale it to a distance-like penalty:
    penalty_scale = 400.0
    turn_angle = math.acos(cosine)
    return penalty_scale * turn_angle / math.pi


# Hearth of the script - Improvded algorithm based on results from the last lecture
def dijkstra(graph, coordinates, start_id, end_id, count_turns=False):
    start_state = (-1, start_id)

    # Distance from start to each state, and predecessor for route reconstruction.
    distances = defaultdict(lambda: math.inf)
    distances[start_state] = 0.0
    predecessors = {start_state: None}

    priority_queue = PriorityQueue()
    queue_order = 0
    priority_queue.put((0.0, queue_order, start_state))
    final_state = None

    while not priority_queue.empty():
        current_cost, _order, state = priority_queue.get()
        previous_node_id, current_node_id = state

        # Ignore an older, more expensive copy of the same state.
        if current_cost > distances[state]:
            continue

        if current_node_id == end_id:
            final_state = state
            break

        for next_node_id, connection in graph[current_node_id].items():
            step_cost = connection["weight"]

            # Penalize turns if requested. The penalty is based on the angle between the previous, current, and next nodes
            if count_turns:
                previous_point = None
                if previous_node_id != -1:
                    previous_point = coordinates[previous_node_id]

                step_cost += get_turn_penalty(
                    previous_point,
                    coordinates[current_node_id],
                    coordinates[next_node_id],
                )

            next_state = (current_node_id, next_node_id)
            new_total_cost = current_cost + step_cost

            # If this new path to the next state is cheaper, update the distance and predecessor, and add it to the queue
            if new_total_cost < distances[next_state]:
                distances[next_state] = new_total_cost
                predecessors[next_state] = state
                queue_order += 1
                priority_queue.put((new_total_cost, queue_order, next_state))

    if final_state is None:
        return math.inf, []

    # Rebuild the route by following the saved previous states backward.
    route = []
    state = final_state
    while state is not None:
        route.append(state[1])
        state = predecessors[state]
    route.reverse()

    return distances[final_state], route


# Bonus task: Calculate the shortest distannce to all noedes
def dijkstra_from_one_node(graph, start_id):
    distances = {node_id: math.inf for node_id in graph}
    distances[start_id] = 0.0

    # Use a priority queue to explore nodes in order of increasing distance from the start node
    priority_queue = PriorityQueue()
    queue_order = 0
    priority_queue.put((0.0, queue_order, start_id))

    while not priority_queue.empty():
        current_distance, _order, current_node_id = priority_queue.get()

        if current_distance > distances[current_node_id]:
            continue

        # Explore neighbors of the current node and update their distances if a shorter path is found
        for next_node_id, connection in graph[current_node_id].items():
            new_distance = current_distance + connection["weight"]
            if new_distance < distances[next_node_id]:
                distances[next_node_id] = new_distance
                queue_order += 1
                priority_queue.put((new_distance, queue_order, next_node_id))

    return distances


# Route statistics
def calculate_route_statistics(graph, route):
    route_connections = []
    for index in range(len(route) - 1):
        start_id = route[index]
        end_id = route[index + 1]
        route_connections.append(graph[start_id][end_id])

    # Calculate total length, straight distance, ascent, and time for the route
    route_edges = [connection["edge"] for connection in route_connections]
    total_length_m = sum(edge["length_m"] for edge in route_edges)
    total_straight_m = sum(edge["straight_m"] for edge in route_edges)

    total_ascent_m = 0.0
    for connection in route_connections:
        height_change = connection["edge"]["height_change_m"]
        if connection["reverse"]:
            height_change = -height_change
        if height_change > 0:
            total_ascent_m += height_change

    time_without_kappa_min = sum(edge["cas"] for edge in route_edges)
    time_with_kappa_min = sum(edge["cas_kappa"] for edge in route_edges)
    average_kappa = total_length_m / total_straight_m if total_straight_m else 1.0

    return {
        "node_count": len(route),
        "length_km": total_length_m / 1000.0,
        "time_without_kappa_min": time_without_kappa_min,
        "time_with_kappa_min": time_with_kappa_min,
        "average_kappa": average_kappa,
        "ascent_m": total_ascent_m,
    }


# Visualization
def save_route_plot(edges, coordinates, routes, title, image_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(18, 12), sharex=True, sharey=True)
    axes = list(axes.flat)

    for axis, (variant, route) in zip(axes, routes.items()):
        # Draw roads faintly in the background so the selected route is clearer.
        for edge in edges:
            axis.plot(
                [edge["start"][0], edge["end"][0]],
                [edge["start"][1], edge["end"][1]],
                color="gray", linewidth=0.35, alpha=0.25, zorder=1,
            )

        route_x = [coordinates[node_id][0] for node_id in route]
        route_y = [coordinates[node_id][1] for node_id in route]
        axis.plot(route_x, route_y, color=VARIANT_COLORS[variant], linewidth=2.0, zorder=3)
        axis.scatter(route_x[0], route_y[0], s=60, marker="*", color="limegreen", edgecolor="black")
        axis.scatter(route_x[-1], route_y[-1], s=60, marker="*", color="red", edgecolor="black")
        axis.set_title(VARIANT_NAMES[variant])
        axis.set_aspect("equal")
        axis.grid(True, alpha=0.15)

    for axis in axes[len(routes):]:
        axis.set_visible(False)

    figure.suptitle(title)
    figure.supxlabel("X S-JTSK [m]")
    figure.supylabel("Y S-JTSK [m]")
    figure.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.08, hspace=0.25, wspace=0.12)
    figure.savefig(image_file, dpi=150)
    plt.close(figure)


# Output files
# Save the shortest distances between all pairs of nodes to a CSV file.
def save_all_pairs_table(graph, coordinates, output_file):
    with open(output_file, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output, delimiter=";")
        writer.writerow(["start_x", "start_y", "cil_x", "cil_y", "vzdalenost_m"])

        for start_id in range(len(coordinates)):
            distances = dijkstra_from_one_node(graph, start_id)

            # Write the distances from the start node to all other nodes in the graph.
            for end_id in range(start_id + 1, len(coordinates)):
                distance = distances[end_id]
                if math.isinf(distance):
                    distance = ""
                writer.writerow([
                    coordinates[start_id][0], coordinates[start_id][1],
                    coordinates[end_id][0], coordinates[end_id][1], distance,
                ])


# Calculated route and variant stats are saved to a CSV file
def save_results_table(rows, output_file):
    column_names = ["trasa", "varianta", "delka_km", "cas_min", "krivost_kappa", "nastoupano_m"]

    with open(output_file, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=column_names, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


# Saving the route points - usable in GIS
def save_route_points(route_points, output_file):
    with open(output_file, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output, delimiter=";")
        writer.writerow(["cesta", "varianta", "poradi", "x", "y"])
        writer.writerows(route_points)


# Main program
def main():
    edges = load_edges(EDGE_FILE)
    towns = load_towns(TOWN_FILE)
    point_to_id, coordinates = make_node_ids(edges)

    graphs = {}
    for variant in VARIANT_NAMES:
        graphs[variant] = build_graph(edges, point_to_id, variant)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    print(f"Graf: {len(coordinates)} uzlů, {len(edges)} hran, {len(towns)} obcí")

    result_rows = []
    route_point_rows = []

    # Process each route defined in ROUTES
    for start_name, end_name in ROUTES:
        if start_name not in towns or end_name not in towns:
            print(f"Upozornění: sídlo {start_name} nebo {end_name} nebylo nalezeno.")
            continue

        # Find the nearest graph nodes to the start and end towns
        start_id = find_nearest_node(towns[start_name], coordinates)
        end_id = find_nearest_node(towns[end_name], coordinates)
        route_name = f"{start_name} -> {end_name}"
        found_routes = {}

        # Calculate the shortest route for each variant and collect statistics
        for variant, variant_name in VARIANT_NAMES.items():
            graph = graphs[variant]
            route_cost, route = dijkstra(graph, coordinates, start_id, end_id, count_turns=(variant == "zatacky"),)

            if not route:
                print(f"  {variant_name}: cesta neexistuje")
                continue

            found_routes[variant] = route
            stats = calculate_route_statistics(graph, route)

            if variant == "cas_kappa":
                displayed_time = stats["time_with_kappa_min"]
            else:
                displayed_time = stats["time_without_kappa_min"]

            result_rows.append({
                "trasa": route_name,
                "varianta": variant_name,
                "delka_km": round(stats["length_km"], 3),
                "cas_min": round(displayed_time, 3),
                "krivost_kappa": round(stats["average_kappa"], 3),
                "nastoupano_m": round(stats["ascent_m"], 3),
            })

            # Save the route points for GIS output
            for order, node_id in enumerate(route, start=1):
                point = coordinates[node_id]
                route_point_rows.append([route_name, variant_name, order, point[0], point[1]])

        # Generate and save a plot of the found routes if any were found
        if found_routes:
            safe_name = f"cesta_{start_name}_{end_name}".replace(" ", "_")
            image_file = os.path.join(OUTPUT_FOLDER, safe_name + ".png")
            save_route_plot(edges, coordinates, found_routes, route_name, image_file)

    # Save the results and route points to CSV files if any routes were found
    if result_rows:
        results_file = os.path.join(OUTPUT_FOLDER, "tabulka_vysledku.csv")
        save_results_table(result_rows, results_file)

        route_file = os.path.join(OUTPUT_FOLDER, "trasa.csv")
        save_route_points(route_point_rows, route_file)

    create_all_pairs = input("Vytvořit tabulku nejkratších vzdáleností všech dvojic? (a/n): ").strip().lower()
    if create_all_pairs == "a":
        all_pairs_graph = graphs["delka"]
        all_pairs_file = os.path.join(OUTPUT_FOLDER, "shortest_distances.csv")
        save_all_pairs_table(all_pairs_graph, coordinates, all_pairs_file)
        print(f"Tabulka všech dvojic uložena: {all_pairs_file}")
    else:
        print("Tabulka všech dvojic nebyla vytvořena.")

    print(f"Výsledky uloženy do složky: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    main()