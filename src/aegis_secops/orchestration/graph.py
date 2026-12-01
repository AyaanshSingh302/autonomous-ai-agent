"""Lightweight LangGraph-style typed StateGraph execution engine."""

from __future__ import annotations

from typing import Callable, Generic, TypeVar

StateT = TypeVar("StateT")
END = "__end__"

NodeFn = Callable[[StateT], StateT]
RouterFn = Callable[[StateT], str]


class CompiledGraph(Generic[StateT]):
    """Executable state machine over typed multi-agent workflow state."""

    def __init__(
        self,
        entry: str,
        nodes: dict[str, NodeFn[StateT]],
        edges: dict[str, str],
        conditional_edges: dict[str, RouterFn[StateT]],
    ) -> None:
        self.entry = entry
        self.nodes = nodes
        self.edges = edges
        self.conditional_edges = conditional_edges

    def invoke(self, state: StateT, max_hops: int = 50) -> StateT:
        current = self.entry
        hops = 0
        while current != END and hops < max_hops:
            if current not in self.nodes:
                raise KeyError(f"Graph node '{current}' is not registered.")
            hops += 1
            state = self.nodes[current](state)
            if current in self.conditional_edges:
                current = self.conditional_edges[current](state)
            elif current in self.edges:
                current = self.edges[current]
            else:
                current = END
        return state


class StateGraph(Generic[StateT]):
    """Builder for directed multi-agent state graphs with conditional routing."""

    def __init__(self) -> None:
        self._entry: str | None = None
        self._nodes: dict[str, NodeFn[StateT]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, RouterFn[StateT]] = {}

    def add_node(self, name: str, fn: NodeFn[StateT]) -> "StateGraph[StateT]":
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> "StateGraph[StateT]":
        self._entry = name
        return self

    def add_edge(self, source: str, target: str) -> "StateGraph[StateT]":
        self._edges[source] = target
        return self

    def add_conditional_edges(
        self, source: str, router: RouterFn[StateT]
    ) -> "StateGraph[StateT]":
        self._conditional_edges[source] = router
        return self

    def compile(self) -> CompiledGraph[StateT]:
        if not self._entry or self._entry not in self._nodes:
            raise ValueError("StateGraph requires a valid entry point.")
        return CompiledGraph(
            entry=self._entry,
            nodes=dict(self._nodes),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
        )
