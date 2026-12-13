from __future__ import annotations

from typing import Callable, Dict, Type


class AgentRegistry:
    registry: Dict[str, Type] = {}

    @classmethod
    def register(cls, *names: str) -> Callable[[Type], Type]:
        def decorator(agent_cls: Type) -> Type:
            for name in names:
                cls.registry[name] = agent_cls
            return agent_cls

        return decorator

    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, name: str, *args, **kwargs):
        if name not in cls.registry:
            raise KeyError(f"Unknown agent '{name}'. Available agents: {sorted(cls.registry)}")
        return cls.registry[name](*args, **kwargs)

    @classmethod
    def get_class(cls, name: str) -> Type:
        if name not in cls.registry:
            raise KeyError(f"Unknown agent '{name}'. Available agents: {sorted(cls.registry)}")
        return cls.registry[name]
