from __future__ import annotations

import random

import numpy as np

from src.models import CVRPInstance, CVRPSolution, Route


def _best_insertion_position(
    route: list[int],
    customer: int,
    dist: np.ndarray,
) -> tuple[int, float]:
    seq = [0] + route + [0]
    best_pos = 0
    best_delta = float("inf")

    for pos in range(1, len(seq)):
        prev_customer = seq[pos - 1]
        next_customer = seq[pos]
        delta = (
            dist[prev_customer, customer]
            + dist[customer, next_customer]
            - dist[prev_customer, next_customer]
        )
        if delta < best_delta:
            best_delta = delta
            best_pos = pos - 1

    return best_pos, best_delta


def _try_fixed_fleet_routes(
    order: list[int],
    instance: CVRPInstance,
    dist: np.ndarray,
) -> list[list[int]] | None:
    num_vehicles = instance.num_vehicles
    if num_vehicles is None or len(order) < num_vehicles:
        return None

    routes = [[customer] for customer in order[:num_vehicles]]
    route_loads = [int(instance.demands[customer]) for customer in order[:num_vehicles]]

    for customer in order[num_vehicles:]:
        demand = int(instance.demands[customer])
        options: list[tuple[int, float, int, int]] = []

        for route_index, route in enumerate(routes):
            new_load = route_loads[route_index] + demand
            if new_load > instance.capacity:
                continue

            position, delta = _best_insertion_position(route, customer, dist)
            options.append((instance.capacity - new_load, delta, route_index, position))

        if not options:
            return None

        _, _, route_index, position = min(options)
        routes[route_index].insert(position, customer)
        route_loads[route_index] += demand

    return routes


def _fixed_fleet_routes(instance: CVRPInstance, dist: np.ndarray) -> list[list[int]]:
    num_vehicles = instance.num_vehicles
    if num_vehicles is None:
        raise ValueError("Missing num_vehicles for fixed-fleet construction.")

    customers = list(range(1, instance.num_customers + 1))
    if len(customers) < num_vehicles:
        raise ValueError("The number of vehicles exceeds the number of customers.")

    base_order = sorted(
        customers,
        key=lambda customer: (-int(instance.demands[customer]), -dist[0, customer]),
    )
    alternate_order = sorted(
        customers,
        key=lambda customer: (-dist[0, customer], -int(instance.demands[customer])),
    )
    orderings = [base_order, alternate_order]

    rng = random.Random(0)
    head = list(base_order[:num_vehicles])
    tail = list(base_order[num_vehicles:])
    for _ in range(8):
        shuffled_tail = list(tail)
        rng.shuffle(shuffled_tail)
        orderings.append(head + shuffled_tail)

    for order in orderings:
        routes = _try_fixed_fleet_routes(order, instance, dist)
        if routes is not None:
            return routes

    raise ValueError(f"Could not build an initial solution with {num_vehicles} routes.")


def clarke_wright(instance: CVRPInstance, dist: np.ndarray) -> CVRPSolution:
    if instance.num_vehicles is not None:
        route_lists = _fixed_fleet_routes(instance, dist)
        solution = CVRPSolution(routes=[Route(customers=customers) for customers in route_lists])
        solution.recompute(dist, instance.demands)
        return solution

    demands = instance.demands
    capacity = instance.capacity
    route_by_customer: dict[int, int] = {}
    routes: dict[int, list[int]] = {}
    route_loads: dict[int, int] = {}

    for customer in range(1, instance.num_customers + 1):
        route_by_customer[customer] = customer
        routes[customer] = [customer]
        route_loads[customer] = int(demands[customer])

    savings: list[tuple[float, int, int]] = []
    for left in range(1, instance.num_customers + 1):
        for right in range(left + 1, instance.num_customers + 1):
            saving = dist[0, left] + dist[0, right] - dist[left, right]
            savings.append((saving, left, right))
    savings.sort(key=lambda item: item[0], reverse=True)

    for _, left_customer, right_customer in savings:
        left_route_id = route_by_customer[left_customer]
        right_route_id = route_by_customer[right_customer]

        if left_route_id == right_route_id:
            continue
        if left_route_id not in routes or right_route_id not in routes:
            continue

        left_route = routes[left_route_id]
        right_route = routes[right_route_id]
        left_is_first = left_route[0] == left_customer
        left_is_last = left_route[-1] == left_customer
        right_is_first = right_route[0] == right_customer
        right_is_last = right_route[-1] == right_customer

        if not ((left_is_first or left_is_last) and (right_is_first or right_is_last)):
            continue

        merged_load = route_loads[left_route_id] + route_loads[right_route_id]
        if merged_load > capacity:
            continue

        if left_is_first:
            left_route = list(reversed(left_route))
        if right_is_last:
            right_route = list(reversed(right_route))

        merged_route = left_route + right_route
        routes[left_route_id] = merged_route
        route_loads[left_route_id] = merged_load
        del routes[right_route_id]
        del route_loads[right_route_id]

        for customer in merged_route:
            route_by_customer[customer] = left_route_id

    solution = CVRPSolution(routes=[Route(customers=list(customers)) for customers in routes.values()])
    solution.recompute(dist, demands)
    return solution
