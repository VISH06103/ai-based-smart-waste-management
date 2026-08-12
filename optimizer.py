import numpy as np
from typing import List, Dict

URGENCY_MULTIPLIERS = {
    "Hazardous": 1.5,
    "Organic": 1.3,
    "Plastic": 1.0,
    "Recyclable": 1.0
}

def haversine_distance(coord1: tuple, coord2: tuple) -> float:
    R = 6371.0  # Earth radius in km
    lat1, lon1 = np.radians(coord1)
    lat2, lon2 = np.radians(coord2)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    return R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))

def optimize_collection_route(depot_location: tuple, bins: List[Dict]) -> Dict:
    eligible_bins = [b for b in bins if b["fill_level"] >= 60.0 or b["waste_type"] == "Hazardous"]
    
    if not eligible_bins:
        return {"route_order": [], "detailed_route": [], "total_distance_km": 0.0, "message": "No bins require immediate collection."}

    for b in eligible_bins:
        multiplier = URGENCY_MULTIPLIERS.get(b["waste_type"], 1.0)
        b["priority"] = b["fill_level"] * multiplier

    unvisited = eligible_bins.copy()
    current_pos = depot_location
    route = []
    total_distance = 0.0

    while unvisited:
        # Score priority over distance ratio
        next_bin = max(
            unvisited, 
            key=lambda item: item["priority"] / (haversine_distance(current_pos, (item["lat"], item["lon"])) + 0.1)
        )
        dist = haversine_distance(current_pos, (next_bin["lat"], next_bin["lon"]))
        total_distance += dist
        current_pos = (next_bin["lat"], next_bin["lon"])
        route.append(next_bin)
        unvisited.remove(next_bin)

    total_distance += haversine_distance(current_pos, depot_location)

    return {
        "route_order": [b["bin_id"] for b in route],
        "detailed_route": route,
        "total_distance_km": round(total_distance, 2)
    }
