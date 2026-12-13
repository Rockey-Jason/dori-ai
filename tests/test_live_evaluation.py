import unittest
from unittest.mock import patch

from scripts.evaluate_live import wait_for_deployed_commit


class DeploymentGateTests(unittest.TestCase):
    def test_waits_until_exact_expected_commit_is_live(self):
        with patch("scripts.evaluate_live.health_commit", side_effect=["old-sha", "target-sha"]) as health, \
             patch("scripts.evaluate_live.time.sleep") as sleep:
            result = wait_for_deployed_commit(
                "https://example.invalid",
                "target-sha",
                timeout=30,
                poll_interval=1,
            )
        self.assertEqual(result, "target-sha")
        self.assertEqual(health.call_count, 2)
        sleep.assert_called_once()

    def test_fails_closed_if_expected_commit_is_not_live(self):
        with patch("scripts.evaluate_live.health_commit", return_value="old-sha"):
            with self.assertRaises(TimeoutError):
                wait_for_deployed_commit(
                    "https://example.invalid",
                    "target-sha",
                    timeout=0,
                    poll_interval=1,
                )

    def test_requires_expected_sha(self):
        with self.assertRaises(ValueError):
            wait_for_deployed_commit(
                "https://example.invalid",
                "",
                timeout=0,
            )


if __name__ == "__main__":
    unittest.main()
