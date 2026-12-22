import csv
import json
import os
import time
from itertools import chain
from vllm.v1.core.sched.scheduler import Scheduler


def may_finish(pending, remaining, total_demand, budget, count, slots):
    return bool(pending and len(remaining) == 1 and 128 < next(iter(remaining.values())) <= 256
                and total_demand <= budget and count <= slots)


class ExperimentScheduler(Scheduler):
    def schedule(self):
        if not hasattr(self, "_writer"):
            self._arm = os.environ["F2_ARM"]
            with open(os.environ["F2_TRACE"]) as f:
                self._ids = {tuple(r["prompt_token_ids"]): r["request_id"] for r in json.load(f)}
            self._request_map = {}
            self._file = open(os.environ["F2_STEPS"], "w", buffering=1)
            self._writer = csv.writer(self._file)
            self._writer.writerow(["time","cap","pending_short","long_prefill_tokens","eligible",
                                   "long_id","remaining","other_demand","total_scheduled",
                                   "extra_tokens","short_ids","other_deficit"])
        start = time.perf_counter()
        requests = list(chain(self.running, self.waiting))
        remaining, demand, short_ids = {}, {}, []
        for r in requests:
            rid = r.request_id
            if rid not in self._request_map:
                self._request_map[rid] = self._ids.get(tuple(r.prompt_token_ids), -1)
            demand[rid] = max(0, r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens)
            if r.num_prompt_tokens <= 64 and r.num_output_tokens == 0:
                short_ids.append(self._request_map[rid])
            elif r.num_prompt_tokens > 64 and r.num_computed_tokens < r.num_prompt_tokens:
                remaining[rid] = r.num_prompt_tokens - r.num_computed_tokens
        eligible = may_finish(short_ids, remaining, sum(demand.values()), self.max_num_scheduled_tokens,
                              len(requests), self.max_num_running_reqs)
        candidate = next(iter(remaining)) if eligible else None
        cfg = self.scheduler_config
        original = cfg.long_prefill_token_threshold
        cap = 128 if short_ids and self._arm != "F512" else 0
        if self._arm == "Tail" and eligible:
            cap = remaining[candidate]
        try:
            cfg.long_prefill_token_threshold = cap
            output = super().schedule()
        finally:
            cfg.long_prefill_token_threshold = original
        actual = output.num_scheduled_tokens
        if actual:
            extra = max(0, actual.get(candidate, 0) - 128) if eligible and self._arm == "Tail" else 0
            deficit = sum(max(0, n - actual.get(k, 0)) for k,n in demand.items() if k != candidate)
            if extra and (deficit or actual[candidate] != remaining[candidate]):
                raise RuntimeError("Tail finished without satisfying protected work")
            self._writer.writerow([start, cap or cfg.max_num_batched_tokens, len(short_ids),
                sum(min(n, remaining.get(k, 0)) for k,n in actual.items()), int(eligible),
                self._request_map.get(candidate, -1), remaining.get(candidate, 0),
                sum(demand.values()) - demand.get(candidate, 0), sum(actual.values()), extra,
                json.dumps(short_ids), deficit])
        return output
