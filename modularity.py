"""Modularity example: small interchangeable modules run inside a pipeline.

This module demonstrates creating small `FeatureModule` classes that expose a
consistent `process` interface and a `Pipeline` class that composes them.
"""

from typing import Callable, Any, List


class FeatureModule:
    """Wraps a callable as a processing module with a stable interface."""

    def __init__(self, name: str, func: Callable[[Any], Any]):
        self.name = name
        self.func = func

    def process(self, data: Any) -> Any:
        return self.func(data)

    def __repr__(self) -> str:
        return f"FeatureModule({self.name!r})"


class Pipeline:
    """Execute a sequence of FeatureModule instances on data."""

    def __init__(self, modules: List[FeatureModule] | None = None):
        self.modules = modules or []

    def add_module(self, module: FeatureModule) -> None:
        self.modules.append(module)

    def run(self, data: Any) -> Any:
        """Pass `data` through each module sequentially and return result."""
        for m in self.modules:
            data = m.process(data)
        return data


if __name__ == "__main__":
    m1 = FeatureModule("double", lambda x: x * 2)
    m2 = FeatureModule("add_three", lambda x: x + 3)
    p = Pipeline([m1, m2])
    print(p.run(5))  # -> 13
