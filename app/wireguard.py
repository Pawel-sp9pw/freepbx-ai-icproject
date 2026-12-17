from pathlib import Path
import subprocess
import time
import logging
import threading

log = logging.getLogger(__name__)
_recovery_lock = threading.Lock()
_last_restart = None
_stale_checks = 0

WG_DIR = Path("/etc/wireguard")
WG_CONF = WG_DIR / "wg0.conf"

def status():
    try:
        p = subprocess.run(
            ["wg", "show", "wg0"],
            capture_output=True, text=True, timeout=5
        )
        if p.returncode == 0:
            return {"ok": True, "active": True, "output": p.stdout.strip()}
        return {"ok": True, "active": False, "output": p.stderr.strip()}
    except FileNotFoundError:
        return {"ok": False, "active": False, "output": "wireguard-tools nie jest zainstalowany"}
    except Exception as e:
        return {"ok": False, "active": False, "output": str(e)}

def apply_config(config_text: str, enable: bool = True):
    config_text = (config_text or "").strip()
    if not config_text:
        raise ValueError("Konfiguracja WireGuard jest pusta.")
    if "[Interface]" not in config_text or "[Peer]" not in config_text:
        raise ValueError("Konfiguracja musi zawierać sekcje [Interface] i [Peer].")

    WG_DIR.mkdir(parents=True, exist_ok=True)
    WG_CONF.write_text(config_text + "\n")
    WG_CONF.chmod(0o600)

    subprocess.run(["systemctl", "disable", "--now", "wg-quick@wg0"], capture_output=True, text=True)

    if enable:
        p = subprocess.run(
            ["systemctl", "enable", "--now", "wg-quick@wg0"],
            capture_output=True, text=True, timeout=20
        )
        if p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout or "Nie udało się uruchomić wg0").strip())
    return status()


def stale_keepalive_peers(handshakes, keepalives, endpoints, now):
    """Only judge peers expected to generate traffic without user activity."""
    def rows(raw):
        return dict(line.split(None, 1) for line in raw.splitlines() if line.strip())

    timestamps = rows(handshakes)
    intervals = rows(keepalives)
    remote = rows(endpoints)
    expected = [
        peer for peer, interval in intervals.items()
        if interval.isdigit() and 0 < int(interval) <= 60
        and remote.get(peer, "(none)") != "(none)"
    ]
    # A working peer is evidence against restarting a shared interface.
    if not expected or any(
        int(stamp) > 0 and now - int(stamp) < 240
        for stamp in timestamps.values() if stamp.isdigit()
    ):
        return False
    return all(
        timestamps.get(peer, "").isdigit()
        and (int(timestamps[peer]) == 0 or now - int(timestamps[peer]) >= 240)
        for peer in expected
    )


def recover_enabled_tunnel():
    """Recover missing interfaces or stale handshakes on enabled client tunnels."""
    global _last_restart, _stale_checks
    with _recovery_lock:
        enabled = subprocess.run(
            ["systemctl", "is-enabled", "wg-quick@wg0"],
            capture_output=True, text=True, timeout=5,
        )
        if enabled.returncode != 0 or enabled.stdout.strip() != "enabled" or not WG_CONF.exists():
            _stale_checks = 0
            return False

        def wg(field):
            return subprocess.run(
                ["wg", "show", "wg0", field],
                capture_output=True, text=True, timeout=5,
            )

        handshakes = wg("latest-handshakes")
        missing = handshakes.returncode != 0
        if not missing:
            keepalives = wg("persistent-keepalive")
            endpoints = wg("endpoints")
            if keepalives.returncode or endpoints.returncode:
                _stale_checks = 0
                return False
            stale = stale_keepalive_peers(
                handshakes.stdout, keepalives.stdout, endpoints.stdout, time.time()
            )
            _stale_checks = _stale_checks + 1 if stale else 0
            if _stale_checks < 3:
                return False
        now = time.monotonic()
        if _last_restart is not None and now - _last_restart < 180:
            return False
        _last_restart = now
        _stale_checks = 0
        log.warning("WireGuard recovery: %s", "missing interface" if missing else "stale keepalive handshakes")
        recovered = subprocess.run(
            ["systemctl", "restart", "wg-quick@wg0"],
            capture_output=True, text=True, timeout=25,
        )
        if recovered.returncode != 0:
            raise RuntimeError("WireGuard recovery failed")
        return True


def request_restart():
    """Queue restart in systemd so it survives a lost HTTP connection."""
    if not WG_CONF.is_file():
        raise RuntimeError("Brak zapisanej konfiguracji wg0.conf.")
    result = subprocess.run(
        ["systemctl", "--no-block", "restart", "wg-quick@wg0.service"],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode:
        raise RuntimeError("Nie udało się zlecić restartu WireGuard: " + result.stderr.strip())
    return {"ok": True, "message": "Zlecono restart WireGuard. Sprawdź status po ponownym połączeniu."}
