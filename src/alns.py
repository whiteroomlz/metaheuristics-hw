from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from src.distance import compute_distance_matrix
from src.initial import clarke_wright
from src.local_search import local_search as apply_local_search
from src.models import CVRPInstance, CVRPSolution
from src.operators import DESTROY_OPERATORS, REPAIR_OPERATORS


@dataclass
class ALNSParams:
    destroy_pct: float = 0.30
    T_start_pct: float = 0.05
    cooling: float = 0.9997
    rho: float = 0.1
    sigma1: int = 33
    sigma2: int = 9
    sigma3: int = 13
    segment_size: int = 100
    max_iter: int = 25_000
    worst_removal_p: int = 5
    related_removal_phi: int = 9
    local_search_enabled: bool = True
    time_limit: float = 300.0
    seed: int = 42


@dataclass
class ALNSResult:
    best_solution: CVRPSolution
    best_cost: float
    convergence: list[float] = field(default_factory=list)
    runtime: float = 0.0
    iterations: int = 0


def _select_operator(weights: list[float], rng: random.Random) -> int:
    total = sum(weights)
    if total < 1e-12:
        return rng.randint(0, len(weights) - 1)

    target = rng.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if target <= cumulative:
            return index
    return len(weights) - 1


def _improve(
    solution: CVRPSolution,
    instance: CVRPInstance,
    dist,
    enabled: bool,
) -> CVRPSolution:
    if not enabled:
        return solution

    improved = apply_local_search(solution.copy(), instance, dist)
    if improved.is_feasible(
        instance.capacity,
        instance.num_customers,
        instance.num_vehicles,
    ):
        return improved
    return solution


def solve(instance: CVRPInstance, params: ALNSParams | None = None) -> ALNSResult:
    if params is None:
        params = ALNSParams()

    rng = random.Random(params.seed)
    dist = compute_distance_matrix(instance)
    current = clarke_wright(instance, dist)
    current = _improve(current, instance, dist, params.local_search_enabled)
    current.recompute(dist, instance.demands)

    if not current.is_feasible(
        instance.capacity,
        instance.num_customers,
        instance.num_vehicles,
    ):
        raise ValueError(f"Initial solution for {instance.name} is infeasible.")

    best = current.copy()
    best_cost = best.total_cost
    n_destroy = len(DESTROY_OPERATORS)
    n_repair = len(REPAIR_OPERATORS)
    destroy_weights = [1.0] * n_destroy
    repair_weights = [1.0] * n_repair
    destroy_scores = [0.0] * n_destroy
    repair_scores = [0.0] * n_repair
    destroy_counts = [0] * n_destroy
    repair_counts = [0] * n_repair

    T = params.T_start_pct * current.total_cost
    if T < 1e-6:
        T = 100.0

    q = max(1, int(params.destroy_pct * instance.num_customers))

    convergence: list[float] = []
    start_time = time.time()

    for iteration in range(1, params.max_iter + 1):
        if time.time() - start_time > params.time_limit:
            break

        d_idx = _select_operator(destroy_weights, rng)
        r_idx = _select_operator(repair_weights, rng)
        destroyed, removed = DESTROY_OPERATORS[d_idx](
            current.copy(),
            instance,
            dist,
            q,
            rng,
            p=params.worst_removal_p,
            phi=params.related_removal_phi,
        )
        candidate = REPAIR_OPERATORS[r_idx](destroyed, removed, instance, dist, rng)
        candidate.routes = [r for r in candidate.routes if r.customers]
        candidate.recompute(dist, instance.demands)

        if not candidate.is_feasible(
            instance.capacity,
            instance.num_customers,
            instance.num_vehicles,
        ):
            continue

        delta = candidate.total_cost - current.total_cost
        score = 0

        if candidate.total_cost < best_cost - 1e-10:
            candidate = _improve(candidate, instance, dist, params.local_search_enabled)
            score = params.sigma1
            best = candidate.copy()
            best_cost = candidate.total_cost
            current = candidate
        elif delta < -1e-10:
            candidate = _improve(candidate, instance, dist, params.local_search_enabled)
            if candidate.total_cost < best_cost - 1e-10:
                score = params.sigma1
                best = candidate.copy()
                best_cost = candidate.total_cost
            else:
                score = params.sigma2
            current = candidate
        elif T > 1e-12 and rng.random() < math.exp(-delta / T):
            score = params.sigma3
            current = candidate

        destroy_scores[d_idx] += score
        repair_scores[r_idx] += score
        destroy_counts[d_idx] += 1
        repair_counts[r_idx] += 1

        if iteration % params.segment_size == 0:
            for index in range(n_destroy):
                if destroy_counts[index] > 0:
                    mean_score = destroy_scores[index] / destroy_counts[index]
                    destroy_weights[index] = (1 - params.rho) * destroy_weights[index] + params.rho * mean_score
                destroy_scores[index] = 0.0
                destroy_counts[index] = 0
            for index in range(n_repair):
                if repair_counts[index] > 0:
                    mean_score = repair_scores[index] / repair_counts[index]
                    repair_weights[index] = (1 - params.rho) * repair_weights[index] + params.rho * mean_score
                repair_scores[index] = 0.0
                repair_counts[index] = 0

        T *= params.cooling
        convergence.append(best_cost)

    return ALNSResult(
        best_solution=best,
        best_cost=best_cost,
        convergence=convergence,
        runtime=time.time() - start_time,
        iterations=len(convergence),
    )
