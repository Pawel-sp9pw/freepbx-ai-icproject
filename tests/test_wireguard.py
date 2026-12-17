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


class WireGuardHandshakeTests(unittest.TestCase):
    def test_stale_client(self):
        self.assertTrue(wireguard.stale_keepalive_peers(
            "peer 700", "peer 25", "peer 192.0.2.1:51820", 1000))

    def test_recent_client(self):
        self.assertFalse(wireguard.stale_keepalive_peers(
            "peer 900", "peer 25", "peer 192.0.2.1:51820", 1000))

    def test_idle_without_keepalive(self):
        self.assertFalse(wireguard.stale_keepalive_peers(
            "peer 0", "peer off", "peer 192.0.2.1:51820", 1000))

    def test_never_connected_client(self):
        self.assertTrue(wireguard.stale_keepalive_peers(
            "peer 0", "peer 25", "peer 192.0.2.1:51820", 1000))

    def test_healthy_shared_peer_prevents_restart(self):
        self.assertFalse(wireguard.stale_keepalive_peers(
            "a 0\nb 950", "a 25\nb off", "a 192.0.2.1:51820\nb (none)", 1000))
