from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CVRPInstance:
    name: str
    coordinates: np.ndarray | None
    demands: np.ndarray
    capacity: int
    edge_weight: np.ndarray | None = None
    edge_weight_type: str | None = None
    num_vehicles: int | None = None
    bks: float | None = None

    @property
    def num_customers(self) -> int:
        return len(self.demands) - 1


@dataclass
class Route:
    customers: list[int] = field(default_factory=list)
    cost: float = field(default=0.0, repr=False)
    load: int = field(default=0, repr=False)

    def __len__(self) -> int:
        return len(self.customers)


@dataclass
class CVRPSolution:
    routes: list[Route] = field(default_factory=list)
    total_cost: float = 0.0

    def recompute(self, dist: np.ndarray, demands: np.ndarray) -> None:
        self.total_cost = 0.0
        for route in self.routes:
            route.load = int(sum(demands[customer] for customer in route.customers))
            route.cost = 0.0
            if route.customers:
                route.cost += dist[0, route.customers[0]]
                for index in range(len(route.customers) - 1):
                    route.cost += dist[route.customers[index], route.customers[index + 1]]
                route.cost += dist[route.customers[-1], 0]
            self.total_cost += route.cost

    def is_feasible(
        self,
        capacity: int,
        num_customers: int | None = None,
        num_vehicles: int | None = None,
    ) -> bool:
        nonempty_routes = [route for route in self.routes if route.customers]

        if any(route.load > capacity for route in nonempty_routes):
            return False

        if num_vehicles is not None and len(nonempty_routes) != num_vehicles:
            return False

        if num_customers is None:
            return True

        seen = [0] * (num_customers + 1)
        for route in nonempty_routes:
            for customer in route.customers:
                if customer < 1 or customer > num_customers:
                    return False
                seen[customer] += 1

        return all(count == 1 for count in seen[1:])

    def get_all_customers(self) -> set[int]:
        return {customer for route in self.routes for customer in route.customers}

    def copy(self) -> "CVRPSolution":
        return copy.deepcopy(self)
