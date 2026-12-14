"""Deterministic deal, cap table and exit waterfall engine.

This package ``__init__`` deliberately imports nothing, so the pure-Python financial core
(``models`` and ``engine``) can be imported without pulling in Polars or Pydantic.
"""
