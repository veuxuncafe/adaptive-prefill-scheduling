import csv
import os
import time
from itertools import chain

from vllm.v1.core.sched.scheduler import Scheduler


class ExperimentScheduler(Scheduler):
    def schedule(self):
        if not hasattr(self, "_step_writer"):
            self._arm = os.environ["F2_ARM"]
            if self._arm == "R":
                with open(os.environ["F2_TAPE"]) as tape:
                    self._caps = tuple(map(int, tape.read().split()))
                assert self._caps and set(self._caps) <= {128, 512}
                self._index = int(os.environ["F2_OFFSET"])
            self._short_len = int(os.environ["F2_SHORT_LEN"])
            self._step_file = open(os.environ["F2_STEPS"], "w", buffering=1)
            self._step_writer = csv.writer(self._step_file)
            self._step_writer.writerow(["time", "cap", "pending_short", "long_prefill_tokens"])

        start = time.perf_counter()
        pending = 0
        remaining = {}
        for req in chain(self.waiting, self.running):
            if req.num_prompt_tokens <= self._short_len:
                pending += int(req.num_output_tokens == 0)
            else:
                remaining[req.request_id] = max(0, req.num_prompt_tokens - req.num_computed_tokens)

        config = self.scheduler_config
        original = config.long_prefill_token_threshold
        if self._arm == "D":
            config.long_prefill_token_threshold = 128 if pending else 0
        elif self._arm == "R":
            config.long_prefill_token_threshold = self._caps[self._index % len(self._caps)]
        cap = config.long_prefill_token_threshold or config.max_num_batched_tokens
        try:
            output = super().schedule()
        finally:
            config.long_prefill_token_threshold = original
        if output.num_scheduled_tokens:
            if self._arm == "R":
                self._index += 1
            long_work = sum(min(count, remaining.get(rid, 0))
                            for rid, count in output.num_scheduled_tokens.items())
            self._step_writer.writerow([start, cap, pending, long_work])
        return output
