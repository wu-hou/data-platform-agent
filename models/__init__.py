"""Lightweight package init for model schemas.

Keep database helpers out of package import side effects so the standalone
agent can run without MongoDB-specific dependencies during local evaluation.
"""

__all__ = []
