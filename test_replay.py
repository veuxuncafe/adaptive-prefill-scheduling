import asyncio
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import reproduce
from gpu import run


class ReplayTest(unittest.TestCase):
    def test_full_plan_from_recorded_responses(self):
        """Exercise calibration, offsets, plan dispatch and fresh analysis with no server."""

        async def replay_archive(root):
            for batch, expected in [("main", 42), ("tail", 9)]:
                with zipfile.ZipFile(run.ROOT / "data" / (batch + ".zip")) as z:

                    def prepare(config, archive):
                        for name in archive.namelist():
                            if name.startswith("trace_"):
                                (run.RUN_DIR / name).write_bytes(archive.read(name))
                        return []

                    async def trial(t, path):
                        self.assertTrue(path.is_file())
                        rid = t["run_id"]
                        name = "steps_" + rid + ".csv"
                        (run.RUN_DIR / name).write_bytes(z.read(name))
                        if rid.startswith("calibration"):
                            return []
                        rows = json.loads(z.read("requests_" + rid + ".json"))
                        if t["arm"] == "R":
                            self.assertEqual(t["offset"], rows[0]["offset"])
                        return rows

                    with (
                        mock.patch.object(run, "prepare", prepare),
                        mock.patch.object(run, "run_trial", side_effect=trial) as call,
                        mock.patch.object(run, "version", return_value="mock"),
                    ):
                        await run.run_batch(batch, root, "offline replay test")
                        self.assertEqual(call.await_count, expected)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            asyncio.run(replay_archive(root))
            reproduce.rebuild(root / "analysis", root)
            self.assertEqual(
                len(reproduce.read_csv(root / "analysis" / "summary.csv")), 30
            )

    def test_reject_incomplete_generation(self):
        class Response:
            is_error = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def aiter_lines(self):
                yield 'data: {"choices":[{"token_ids":[1]}]}'
                yield "data: [DONE]"

        client = mock.Mock()
        client.stream.return_value = Response()
        with self.assertRaisesRegex(RuntimeError, "32 output"):
            asyncio.run(
                run.send_request(
                    client,
                    dict(prompt_token_ids=[1], request_id=1, arrival_s=0),
                    0,
                    "D",
                )
            )


if __name__ == "__main__":
    unittest.main()
