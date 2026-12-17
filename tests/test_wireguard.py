import unittest
from unittest.mock import patch
from types import SimpleNamespace
from app import wireguard


class WireGuardRestartTests(unittest.TestCase):
    @patch.object(wireguard, "WG_CONF")
    @patch.object(wireguard.subprocess, "run")
    def test_restart_uses_saved_config_and_detaches(self, run, conf):
        conf.is_file.return_value = True
        run.return_value = SimpleNamespace(returncode=0, stderr="")
        self.assertTrue(wireguard.request_restart()["ok"])
        self.assertEqual(run.call_args.args[0], [
            "systemctl", "--no-block", "restart", "wg-quick@wg0.service"
        ])

    @patch.object(wireguard, "WG_CONF")
    @patch.object(wireguard.subprocess, "run")
    def test_missing_config(self, run, conf):
        conf.is_file.return_value = False
        with self.assertRaises(RuntimeError):
            wireguard.request_restart()
        run.assert_not_called()

    @patch.object(wireguard, "WG_CONF")
    @patch.object(wireguard.subprocess, "run")
    def test_failed_restart_request(self, run, conf):
        conf.is_file.return_value = True
        run.return_value = SimpleNamespace(returncode=1, stderr="error")
        with self.assertRaises(RuntimeError):
            wireguard.request_restart()
