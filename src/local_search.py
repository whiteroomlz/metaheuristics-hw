from __future__ import annotations

import numpy as np

from src.models import CVRPInstance, CVRPSolution


def _removal_delta(customers: list[int], index: int, dist: np.ndarray) -> float:
    prev_customer = 0 if index == 0 else customers[index - 1]
    current_customer = customers[index]
    next_customer = 0 if index == len(customers) - 1 else customers[index + 1]
    return (
        dist[prev_customer, current_customer]
        + dist[current_customer, next_customer]
        - dist[prev_customer, next_customer]
    )


def _insertion_delta(customers: list[int], position: int, customer: int, dist: np.ndarray) -> float:
    prev_customer = 0 if position == 0 else customers[position - 1]
    next_customer = 0 if position == len(customers) else customers[position]
    return (
        dist[prev_customer, customer]
        + dist[customer, next_customer]
        - dist[prev_customer, next_customer]
    )


def _two_opt(customers: list[int], dist: np.ndarray) -> bool:
    if len(customers) < 2:
        return False

    improved = False
    for start in range(len(customers) - 1):
        for end in range(start + 1, len(customers)):
            prev_customer = 0 if start == 0 else customers[start - 1]
            next_customer = 0 if end == len(customers) - 1 else customers[end + 1]
            old_cost = dist[prev_customer, customers[start]] + dist[customers[end], next_customer]
            new_cost = dist[prev_customer, customers[end]] + dist[customers[start], next_customer]
            if new_cost < old_cost - 1e-10:
                customers[start:end + 1] = customers[start:end + 1][::-1]
                improved = True
    return improved


def _relocate(sol: CVRPSolution, dist: np.ndarray, demands: np.ndarray, capacity: int) -> bool:
    for source_index, source_route in enumerate(sol.routes):
        if len(source_route.customers) <= 1:
            continue

        for customer_index, customer in enumerate(source_route.customers):
            removal_delta = _removal_delta(source_route.customers, customer_index, dist)

            for target_index, target_route in enumerate(sol.routes):
                if source_index == target_index:
                    continue
                if target_route.load + demands[customer] > capacity:
                    continue

                for position in range(len(target_route.customers) + 1):
                    insertion_delta = _insertion_delta(target_route.customers, position, customer, dist)
                    if insertion_delta < removal_delta - 1e-10:
                        source_route.customers.pop(customer_index)
                        source_route.load -= int(demands[customer])
                        target_route.customers.insert(position, customer)
                        target_route.load += int(demands[customer])
                        return True
    return False


def _swap(sol: CVRPSolution, dist: np.ndarray, demands: np.ndarray, capacity: int) -> bool:
    for left_index in range(len(sol.routes)):
        for right_index in range(left_index + 1, len(sol.routes)):
            left_route = sol.routes[left_index]
            right_route = sol.routes[right_index]

            for left_customer_index, left_customer in enumerate(left_route.customers):
                for right_customer_index, right_customer in enumerate(right_route.customers):
                    left_load = left_route.load - int(demands[left_customer]) + int(demands[right_customer])
                    right_load = right_route.load - int(demands[right_customer]) + int(demands[left_customer])
                    if left_load > capacity or right_load > capacity:
                        continue

                    left_prev = 0 if left_customer_index == 0 else left_route.customers[left_customer_index - 1]
                    left_next = 0 if left_customer_index == len(left_route.customers) - 1 else left_route.customers[left_customer_index + 1]
                    right_prev = 0 if right_customer_index == 0 else right_route.customers[right_customer_index - 1]
                    right_next = 0 if right_customer_index == len(right_route.customers) - 1 else right_route.customers[right_customer_index + 1]

                    old_cost = (
                        dist[left_prev, left_customer]
                        + dist[left_customer, left_next]
                        + dist[right_prev, right_customer]
                        + dist[right_customer, right_next]
                    )
                    new_cost = (
                        dist[left_prev, right_customer]
                        + dist[right_customer, left_next]
                        + dist[right_prev, left_customer]
                        + dist[left_customer, right_next]
                    )
                    delta = new_cost - old_cost

                    if delta < -1e-10:
                        left_route.customers[left_customer_index] = right_customer
                        right_route.customers[right_customer_index] = left_customer
                        left_route.load = left_load
                        right_route.load = right_load
                        return True
    return False


def _or_opt(sol: CVRPSolution, dist: np.ndarray, demands: np.ndarray, capacity: int) -> bool:
    for segment_length in (1, 2, 3):
        for source_index, source_route in enumerate(sol.routes):
            if len(source_route.customers) < segment_length:
                continue
            if len(source_route.customers) == segment_length:
                continue

            for start in range(len(source_route.customers) - segment_length + 1):
                segment = source_route.customers[start:start + segment_length]
                segment_load = sum(int(demands[customer]) for customer in segment)
                prev_customer = 0 if start == 0 else source_route.customers[start - 1]
                next_customer = (
                    0
                    if start + segment_length == len(source_route.customers)
                    else source_route.customers[start + segment_length]
                )
                removal_delta = (
                    dist[prev_customer, segment[0]]
                    + dist[segment[-1], next_customer]
                    - dist[prev_customer, next_customer]
                )

                for target_index, target_route in enumerate(sol.routes):
                    if source_index == target_index:
                        continue
                    if target_route.load + segment_load > capacity:
                        continue

                    for position in range(len(target_route.customers) + 1):
                        prev_target = 0 if position == 0 else target_route.customers[position - 1]
                        next_target = 0 if position == len(target_route.customers) else target_route.customers[position]
                        insertion_delta = (
                            dist[prev_target, segment[0]]
                            + dist[segment[-1], next_target]
                            - dist[prev_target, next_target]
                        )
                        if insertion_delta < removal_delta - 1e-10:
                            del source_route.customers[start:start + segment_length]
                            source_route.load -= segment_load
                            for offset, customer in enumerate(segment):
                                target_route.customers.insert(position + offset, customer)
                            target_route.load += segment_load
                            return True
    return False


def local_search(sol: CVRPSolution, instance: CVRPInstance, dist: np.ndarray) -> CVRPSolution:
    demands = instance.demands
    capacity = instance.capacity
    sol.recompute(dist, demands)

    improved = True
    while improved:
        improved = False
        for route in sol.routes:
            if _two_opt(route.customers, dist):
                improved = True
        if _relocate(sol, dist, demands, capacity):
            improved = True
            continue
        if _swap(sol, dist, demands, capacity):
            improved = True
            continue
        if _or_opt(sol, dist, demands, capacity):
            improved = True
            continue

    sol.routes = [route for route in sol.routes if route.customers]
    sol.recompute(dist, demands)
    return sol
