from __future__ import annotations

import csv
from pathlib import Path

from src.alns import ALNSParams, solve
from src.models import CVRPInstance


def run_instance_experiment(
    set_name: str,
    instance: CVRPInstance,
    num_runs: int,
    params: ALNSParams,
    convergence_dir: str | Path,
) -> list[dict[str, float | int | str | None]]:
    convergence_dir = Path(convergence_dir)
    convergence_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str | None]] = []
    for run in range(1, num_runs + 1):
        run_params = ALNSParams(**vars(params))
        run_params.seed = params.seed + run - 1
        result = solve(instance, run_params)
        route_count = len([route for route in result.best_solution.routes if route.customers])

        if instance.num_vehicles is not None and route_count != instance.num_vehicles:
            raise ValueError(
                f"{instance.name}: expected {instance.num_vehicles} routes, got {route_count}."
            )

        gap = None
        if instance.bks is not None and instance.bks > 0:
            gap = (result.best_cost - instance.bks) / instance.bks * 100.0

        rows.append(
            {
                "instance": instance.name,
                "set": set_name,
                "n_customers": instance.num_customers,
                "num_vehicles": instance.num_vehicles,
                "route_count": route_count,
                "capacity": instance.capacity,
                "run": run,
                "best_cost": round(result.best_cost, 2),
                "bks": instance.bks,
                "gap_pct": round(gap, 2) if gap is not None else None,
                "runtime_s": round(result.runtime, 2),
                "iterations": result.iterations,
                "destroy_pct": run_params.destroy_pct,
                "T_start_pct": run_params.T_start_pct,
                "cooling": run_params.cooling,
                "rho": run_params.rho,
                "sigma1": run_params.sigma1,
                "sigma2": run_params.sigma2,
                "sigma3": run_params.sigma3,
                "segment_size": run_params.segment_size,
                "max_iter": run_params.max_iter,
            }
        )

        convergence_path = convergence_dir / f"{instance.name}_run{run}.csv"
        with convergence_path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["iteration", "best_cost"])
            for iteration, cost in enumerate(result.convergence, start=1):
                writer.writerow([iteration, cost])

    return rows
