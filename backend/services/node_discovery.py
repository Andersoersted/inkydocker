"""Node discovery service: mDNS/Zeroconf browsing, self-registration registry, and LAN probing."""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.services.device_client import DeviceCommunicationError, fetch_display_info

logger = logging.getLogger(__name__)

MDNS_SERVICE_TYPE = "_inkynode._tcp.local."
ANNOUNCE_TTL_SECONDS = 900  # 15 minutes


class NodeDiscoveryRegistry:
    """Thread-safe registry for announced and discovered inky-node instances."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._nodes: Dict[str, Dict[str, Any]] = {}

    def _prune_locked(self) -> None:
        now = time.time()
        expired = [
            key
            for key, item in self._nodes.items()
            if now - item.get("_seen_ts", 0) > ANNOUNCE_TTL_SECONDS
        ]
        for key in expired:
            del self._nodes[key]

    def record_node(self, node: Dict[str, Any]) -> Dict[str, Any]:
        """Store or refresh a discovered/announced node keyed by node_id or address."""
        address = str(node.get("address") or "").strip().rstrip("/")
        node_id = str(node.get("node_id") or "").strip() or None
        key = node_id or address
        if not key:
            raise ValueError("Node must provide an address or node_id")

        now_iso = datetime.now(timezone.utc).isoformat()
        record = {
            "key": key,
            "node_id": node_id,
            "friendly_name": str(node.get("friendly_name") or node.get("hostname") or address).strip(),
            "hostname": node.get("hostname"),
            "address": address,
            "display_name": str(node.get("display_name") or "Inky Display").strip(),
            "resolution": str(node.get("resolution") or "800x480").strip(),
            "orientation": str(node.get("orientation") or "landscape").strip().lower(),
            "node_version": str(node.get("node_version") or node.get("version") or "1.0"),
            "capabilities": list(node.get("capabilities") or []),
            "source": str(node.get("source") or "announce"),
            "has_token": bool(node.get("api_token")),
            "api_token": node.get("api_token"),
            "last_seen_at": now_iso,
            "_seen_ts": time.time(),
        }
        with self._lock:
            self._prune_locked()
            self._nodes[key] = record
        return self._public_view(record)

    def remove(self, key_or_address: str) -> None:
        with self._lock:
            to_remove = [
                k
                for k, v in self._nodes.items()
                if k == key_or_address or v.get("address") == key_or_address or v.get("node_id") == key_or_address
            ]
            for k in to_remove:
                del self._nodes[k]

    def get_with_token(self, key_or_address: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            self._prune_locked()
            for k, v in self._nodes.items():
                if k == key_or_address or v.get("address") == key_or_address or v.get("node_id") == key_or_address:
                    return dict(v)
        return None

    def list_nodes(self) -> List[Dict[str, Any]]:
        with self._lock:
            self._prune_locked()
            return [self._public_view(v) for v in self._nodes.values()]

    def clear(self) -> None:
        with self._lock:
            self._nodes.clear()

    @staticmethod
    def _public_view(record: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in record.items() if k not in ("_seen_ts", "api_token")}


discovery_registry = NodeDiscoveryRegistry()


def scan_mdns(timeout: float = 2.0) -> List[Dict[str, Any]]:
    """Browse local network for `_inkynode._tcp.local.` mDNS services."""
    try:
        from zeroconf import ServiceBrowser, ServiceListener, Zeroconf
    except ImportError:
        logger.debug("zeroconf not installed; skipping mDNS scan.")
        return []

    found: List[Dict[str, Any]] = []

    class _Listener(ServiceListener):
        def add_service(self, zc: Zeroconf, type_: str, name: str) -> None:
            try:
                info = zc.get_service_info(type_, name, timeout=1500)
                if not info:
                    return
                addresses = [socket.inet_ntoa(addr) for addr in info.addresses if len(addr) == 4]
                if not addresses:
                    return
                ip = addresses[0]
                port = info.port or 5000
                props = {
                    (k.decode("utf-8", errors="ignore") if isinstance(k, bytes) else str(k)): (
                        v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else str(v)
                    )
                    for k, v in (info.properties or {}).items()
                }
                address = f"{ip}:{port}" if port != 80 else ip
                model = props.get("model", "")
                colour = props.get("colour", "")
                display_name = f"{model} ({colour})".strip() if model and colour else (model or "Inky Node")
                node = discovery_registry.record_node(
                    {
                        "node_id": props.get("node_id") or name.split(".")[0],
                        "friendly_name": props.get("friendly_name") or props.get("hostname") or name.split(".")[0],
                        "hostname": props.get("hostname") or (info.server.rstrip(".") if info.server else None),
                        "address": address,
                        "display_name": display_name,
                        "resolution": props.get("resolution") or "800x480",
                        "orientation": props.get("orientation") or "landscape",
                        "node_version": props.get("version") or "1.0",
                        "source": "mdns",
                    }
                )
                found.append(node)
            except Exception as exc:
                logger.debug("Error parsing mDNS service %s: %s", name, exc)

        def update_service(self, zc: Zeroconf, type_: str, name: str) -> None:
            self.add_service(zc, type_, name)

        def remove_service(self, zc: Zeroconf, type_: str, name: str) -> None:
            pass

    zc = None
    try:
        zc = Zeroconf()
        ServiceBrowser(zc, MDNS_SERVICE_TYPE, _Listener())
        time.sleep(max(0.5, min(timeout, 5.0)))
    except Exception as exc:
        logger.warning("mDNS scan failed (common inside Docker bridge networks): %s", exc)
    finally:
        if zc is not None:
            try:
                zc.close()
            except Exception:
                pass

    return found


def scan_subnet(cidr: str, port: int = 5000, timeout: float = 0.8) -> List[Dict[str, Any]]:
    """Probe a local CIDR subnet (up to /24) for inky-node / rpiinky HTTP endpoints."""
    try:
        network = ipaddress.ip_network(cidr.strip(), strict=False)
    except ValueError as exc:
        raise ValueError(f"Invalid subnet CIDR '{cidr}': {exc}") from exc

    if network.num_addresses > 256:
        raise ValueError("Subnet scan is limited to /24 (256 addresses) or smaller for speed.")

    hosts = [str(ip) for ip in network.hosts()]
    found: List[Dict[str, Any]] = []

    def _probe(ip: str) -> Optional[Dict[str, Any]]:
        addr = f"{ip}:{port}" if port != 80 else ip
        try:
            info = fetch_display_info(addr, timeout=timeout)
            return discovery_registry.record_node(
                {
                    "node_id": info.get("node_id"),
                    "friendly_name": info.get("hostname") or f"Inky ({ip})",
                    "hostname": info.get("hostname"),
                    "address": addr,
                    "display_name": info.get("display_name"),
                    "resolution": info.get("resolution"),
                    "orientation": info.get("orientation"),
                    "node_version": info.get("node_version"),
                    "capabilities": info.get("capabilities"),
                    "source": "scan",
                }
            )
        except DeviceCommunicationError:
            return None

    with ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(_probe, ip) for ip in hosts]
        for fut in as_completed(futures):
            result = fut.result()
            if result:
                found.append(result)

    return found
