"""RS variant of the frozen RepairEpisode.

Only the local solve is replaced.  Diagnostics still use the original solver;
the host lifecycle, formal FE accounting, path checks and acceptance remain
unchanged.
"""
from __future__ import annotations

from .l2_episode import LocalStop, RepairEpisode, V0
from .rs_solver import solve_rs_local


class RSEpisode(RepairEpisode):
    def _solve(self, visit, problem, *, feasibility_only=False, retry_reserve=False):
        if feasibility_only:
            return super()._solve(visit, problem, feasibility_only=True,
                                  retry_reserve=retry_reserve)

        def started():
            if visit["solver_calls"] >= V0["group_solver_calls"]:
                raise LocalStop("GroupVisit solve count exhausted")
            visit["solver_calls"] += 1
            self.state["counts"]["solves"] += 1
            self._save("local_solve_started")

        limit = self._remaining_solve_time()
        if limit <= 0:
            raise LocalStop("No effective solve time")
        remaining = V0["group_solver_calls"] - visit["solver_calls"]
        if remaining <= 0:
            raise LocalStop("GroupVisit solve count exhausted")
        return solve_rs_local(
            self.scene, problem, max_solver_calls=remaining,
            max_sweeps=max(1, remaining // 4), time_limit=limit,
            on_start=started, budget_check=self._check_work)
