"""Runtime package for the PLE harness. Development evals live outside this package."""

__all__ = ["solve"]


def solve(session):
  from harness import solve as _solve

  return _solve(session)
