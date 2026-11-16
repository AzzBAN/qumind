"""Address policy (D30): only public unicast destinations, on allowed ports and hosts."""

import ipaddress
from dataclasses import dataclass, field

from qumind.core.config import DEFAULT_FETCH_PORT, FetchSettings

type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
type IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

# Ranges ``is_global`` accepts (or may accept on other Python versions) that must stay closed:
# the Azure host endpoint, the IETF protocol assignments block (192.0.0.0/24, whose
# 192.0.0.9/.10 are "global" but are service-discovery anycast), and deprecated IPv6
# site-local space (fec0::/10).
BUILTIN_DENY_CIDRS: tuple[IPNetwork, ...] = (
    ipaddress.ip_network("168.63.129.16/32"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("fec0::/10"),
)
# NAT64 translators reach arbitrary IPv4 hosts (including internal ones), so refuse outright.
NAT64_NETWORKS: tuple[IPNetwork, ...] = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)


def normalize_host(host: str) -> str:
    """Lowercase and drop one trailing dot, so ``Example.com.`` equals ``example.com``."""
    host = host.strip().lower()
    return host[:-1] if host.endswith(".") and len(host) > 1 else host


def _parse(address: str | IPAddress) -> IPAddress | None:
    if not isinstance(address, str):
        return address
    try:
        return ipaddress.ip_address(address)
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class AddressPolicy:
    """Decides which destinations an outbound request may reach."""

    deny_cidrs: tuple[IPNetwork, ...] = ()
    allowed_ports: frozenset[int] = frozenset({DEFAULT_FETCH_PORT})
    allowed_hosts: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def from_settings(cls, settings: FetchSettings) -> "AddressPolicy":
        return cls(
            deny_cidrs=tuple(ipaddress.ip_network(c, strict=False) for c in settings.deny_cidrs),
            allowed_ports=frozenset(settings.allowed_ports),
            allowed_hosts=frozenset(normalize_host(h) for h in settings.allowed_hosts),
        )

    def is_port_allowed(self, port: int) -> bool:
        return port in self.allowed_ports

    def is_host_allowed(self, host: str) -> bool:
        return not self.allowed_hosts or normalize_host(host) in self.allowed_hosts

    def is_allowed(self, address: str | IPAddress) -> bool:
        """True only for public unicast addresses, after unwrapping embedded IPv4 forms."""
        ip = _parse(address)
        if ip is None:
            return False
        return all(self._is_public(candidate) for candidate in self._with_embedded(ip))

    def _with_embedded(self, ip: IPAddress) -> list[IPAddress]:
        """The address plus any IPv4 address it wraps; a wrapped address must pass too."""
        found: list[IPAddress] = [ip]
        if isinstance(ip, ipaddress.IPv6Address):
            if ip.ipv4_mapped is not None:
                found.append(ip.ipv4_mapped)
            if ip.sixtofour is not None:
                found.append(ip.sixtofour)
            if ip.teredo is not None:
                found.extend(ip.teredo)
        return found

    def _is_public(self, ip: IPAddress) -> bool:
        if any(ip in net for net in (*BUILTIN_DENY_CIDRS, *NAT64_NETWORKS, *self.deny_cidrs)):
            return False
        # ``is_global`` alone is True for multicast, so those are excluded explicitly.
        return ip.is_global and not ip.is_multicast and not ip.is_reserved
