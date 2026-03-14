from __future__ import annotations

import math
import random

import numpy as np

from src.models import CVRPInstance, CVRPSolution, Route


def _remove_customers(sol: CVRPSolution, to_remove: set[int], demands: np.ndarray) -> CVRPSolution:
    routes: list[Route] = []
    for route in sol.routes:
        customers = [customer for customer in route.customers if customer not in to_remove]
        routes.append(
            Route(
                customers=customers,
                load=int(sum(demands[customer] for customer in customers)),
            )
        )
    return CVRPSolution(routes=routes)


def _customer_contribution(sol: CVRPSolution, dist: np.ndarray) -> dict[int, float]:
    contrib: dict[int, float] = {}
    for route in sol.routes:
        seq = [0] + route.customers + [0]
        for index in range(1, len(seq) - 1):
            prev_customer, customer, next_customer = seq[index - 1], seq[index], seq[index + 1]
            contrib[customer] = (
                dist[prev_customer, customer]
                + dist[customer, next_customer]
                - dist[prev_customer, next_customer]
            )
    return contrib


def random_removal(
    sol: CVRPSolution,
    instance: CVRPInstance,
    dist: np.ndarray,
    q: int,
    rng: random.Random,
    **kwargs,
) -> tuple[CVRPSolution, list[int]]:
    all_customers = list(sol.get_all_customers())
    removed = rng.sample(all_customers, min(q, len(all_customers)))
    return _remove_customers(sol, set(removed), instance.demands), removed


def worst_removal(
    sol: CVRPSolution,
    instance: CVRPInstance,
    dist: np.ndarray,
    q: int,
    rng: random.Random,
    p: int = 5,
    **kwargs,
) -> tuple[CVRPSolution, list[int]]:
    contribution = _customer_contribution(sol, dist)
    ranked = sorted(contribution, key=lambda customer: -contribution[customer])
    remaining = list(ranked)
    removed: list[int] = []

    for _ in range(min(q, len(remaining))):
        if not remaining:
            break
        index = int(rng.random() ** p * len(remaining))
        removed.append(remaining.pop(min(index, len(remaining) - 1)))

    return _remove_customers(sol, set(removed), instance.demands), removed


def related_removal(
    sol: CVRPSolution,
    instance: CVRPInstance,
    dist: np.ndarray,
    q: int,
    rng: random.Random,
    phi: int = 9,
    **kwargs,
) -> tuple[CVRPSolution, list[int]]:
    all_customers = list(sol.get_all_customers())
    if not all_customers:
        return sol, []

    removed = [rng.choice(all_customers)]
    removed_set = set(removed)

    while len(removed) < min(q, len(all_customers)):
        ref_customer = rng.choice(removed)
        candidates = [customer for customer in all_customers if customer not in removed_set]
        if not candidates:
            break
        candidates.sort(key=lambda customer: dist[ref_customer, customer])
        index = int(rng.random() ** phi * len(candidates))
        chosen = candidates[min(index, len(candidates) - 1)]
        removed.append(chosen)
        removed_set.add(chosen)

    return _remove_customers(sol, removed_set, instance.demands), removed


def _best_insertion_position(
    route_customers: list[int],
    customer: int,
    dist: np.ndarray,
    demands: np.ndarray,
    current_load: int,
    capacity: int,
) -> tuple[int, float] | None:
    if current_load + demands[customer] > capacity:
        return None

    seq = [0] + route_customers + [0]
    best_pos: int | None = None
    best_delta = math.inf

    for pos in range(1, len(seq)):
        prev_customer, next_customer = seq[pos - 1], seq[pos]
        delta = (
            dist[prev_customer, customer]
            + dist[customer, next_customer]
            - dist[prev_customer, next_customer]
        )
        if delta < best_delta:
            best_delta = delta
            best_pos = pos - 1

    if best_pos is None:
        return None

    return best_pos, best_delta


def greedy_insertion(
    sol: CVRPSolution,
    removed: list[int],
    instance: CVRPInstance,
    dist: np.ndarray,
    rng: random.Random,
    **kwargs,
) -> CVRPSolution:
    to_insert = list(removed)
    rng.shuffle(to_insert)

    for customer in to_insert:
        best_route_idx: int | None = None
        best_pos: int | None = None
        best_delta = math.inf

        for route_idx, route in enumerate(sol.routes):
            result = _best_insertion_position(
                route.customers,
                customer,
                dist,
                instance.demands,
                route.load,
                instance.capacity,
            )
            if result is None:
                continue

            pos, delta = result
            if delta < best_delta:
                best_delta = delta
                best_pos = pos
                best_route_idx = route_idx

        if best_route_idx is None or best_pos is None:
            if instance.num_vehicles is not None:
                return sol

            new_route = Route(
                customers=[customer],
                load=int(instance.demands[customer]),
                cost=dist[0, customer] + dist[customer, 0],
            )
            sol.routes.append(new_route)
            sol.total_cost += new_route.cost
            continue

        sol.routes[best_route_idx].customers.insert(best_pos, customer)
        sol.routes[best_route_idx].load += int(instance.demands[customer])
        sol.total_cost += best_delta

    return sol


def regret_2_insertion(
    sol: CVRPSolution,
    removed: list[int],
    instance: CVRPInstance,
    dist: np.ndarray,
    rng: random.Random,
    **kwargs,
) -> CVRPSolution:
    remaining = list(removed)

    while remaining:
        best_customer: int | None = None
        best_regret = -math.inf
        best_route_idx: int | None = None
        best_pos: int | None = None
        best_delta = math.inf

        for customer in remaining:
            options: list[tuple[float, int, int]] = []
            for route_idx, route in enumerate(sol.routes):
                result = _best_insertion_position(
                    route.customers,
                    customer,
                    dist,
                    instance.demands,
                    route.load,
                    instance.capacity,
                )
                if result is not None:
                    pos, delta = result
                    options.append((delta, route_idx, pos))

            if instance.num_vehicles is None:
                options.append((dist[0, customer] + dist[customer, 0], -1, 0))

            if not options:
                return sol

            options.sort(key=lambda option: option[0])

            regret = options[1][0] - options[0][0] if len(options) > 1 else options[0][0]
            if regret > best_regret or (regret == best_regret and options[0][0] < best_delta):
                best_customer = customer
                best_regret = regret
                best_delta = options[0][0]
                best_route_idx = options[0][1]
                best_pos = options[0][2]

        if best_customer is None:
            break

        remaining.remove(best_customer)

        if best_route_idx == -1 or best_route_idx is None:
            if instance.num_vehicles is not None:
                return sol

            new_route = Route(
                customers=[best_customer],
                load=int(instance.demands[best_customer]),
                cost=dist[0, best_customer] + dist[best_customer, 0],
            )
            sol.routes.append(new_route)
            sol.total_cost += new_route.cost
            continue

        sol.routes[best_route_idx].customers.insert(best_pos, best_customer)
        sol.routes[best_route_idx].load += int(instance.demands[best_customer])
        sol.total_cost += best_delta

    return sol


DESTROY_OPERATORS = [random_removal, worst_removal, related_removal]
REPAIR_OPERATORS = [greedy_insertion, regret_2_insertion]
