def derive_costs(total_cost: float):
    material_cost = total_cost * 0.60
    labour_cost = total_cost * 0.30
    misc_cost = total_cost * 0.10

    # Simple duration heuristic (months)
    time_months = max(4, round(total_cost / 500000, 1))

    return {
        "material_cost": round(material_cost, 2),
        "labour_cost": round(labour_cost, 2),
        "misc_cost": round(misc_cost, 2),
        "time_months": time_months
    }
