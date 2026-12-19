"""Diagnostic probe protocol for spectral, bias-variance, and active-vision suites."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class DiagnosticProbe(Protocol):
    """Protocol implemented by all paper diagnostic probes."""

    name: str

    def run(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the probe and return structured metrics / figure payloads."""
