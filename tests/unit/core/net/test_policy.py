import ipaddress

import pytest

from qumind.core.net.policy import AddressPolicy

BLOCKED = [
    "127.0.0.1",
    "127.255.255.254",
    "10.0.0.1",
    "172.16.0.1",
    "192.168.1.1",
    "169.254.169.254",
    "169.254.0.1",
    "100.64.0.1",
    "100.100.100.200",
    "0.0.0.0",  # noqa: S104  # the address under test
    "255.255.255.255",
    "224.0.0.1",
    "239.255.255.250",
    "240.0.0.1",
    "192.0.0.192",
    "198.18.0.1",
    "192.0.2.1",
    "168.63.129.16",
    "192.0.0.1",
    "192.0.0.9",  # globally reachable per IANA, but the whole /24 is refused
    "fec0::1",
    "feff:ffff::1",
    "::",
    "::1",
    "fe80::1",
    "fc00::1",
    "fd00:ec2::254",
    "ff02::1",
    "::ffff:127.0.0.1",
    "::ffff:10.0.0.1",
    "64:ff9b::a00:1",
    "64:ff9b::808:808",  # NAT64 of a public address is still refused outright
    "64:ff9b:1::1",
    "2002:7f00:1::",
    "2002:a00:1::",
    "2001:db8::1",
    "2001::1",
]


@pytest.mark.parametrize("address", BLOCKED)
def test_address_policy_blocks(address: str) -> None:
    assert AddressPolicy().is_allowed(address) is False


@pytest.mark.parametrize("address", BLOCKED)
def test_address_policy_blocks_parsed_address_objects(address: str) -> None:
    assert AddressPolicy().is_allowed(ipaddress.ip_address(address)) is False


@pytest.mark.parametrize("address", ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"])
def test_address_policy_allows_public_unicast(address: str) -> None:
    assert AddressPolicy().is_allowed(address) is True


def test_address_policy_allows_ipv4_mapped_public_address() -> None:
    assert AddressPolicy().is_allowed("::ffff:8.8.8.8") is True


def test_configured_deny_cidr_blocks_public_address() -> None:
    policy = AddressPolicy(deny_cidrs=(ipaddress.ip_network("8.8.8.0/24"),))

    assert policy.is_allowed("8.8.8.8") is False
    assert policy.is_allowed("1.1.1.1") is True


def test_configured_deny_cidr_applies_to_embedded_ipv4() -> None:
    policy = AddressPolicy(deny_cidrs=(ipaddress.ip_network("8.8.8.0/24"),))

    assert policy.is_allowed("::ffff:8.8.8.8") is False


@pytest.mark.parametrize("garbage", ["", "not-an-ip", "1.2.3", "8.8.8.8/32"])
def test_address_policy_rejects_unparseable_input(garbage: str) -> None:
    assert AddressPolicy().is_allowed(garbage) is False


def test_port_allow_list_defaults_to_https_only() -> None:
    policy = AddressPolicy()

    assert policy.is_port_allowed(443) is True
    assert policy.is_port_allowed(8443) is False


def test_host_allow_list_is_open_when_empty_and_exact_when_set() -> None:
    assert AddressPolicy().is_host_allowed("anything.example") is True
    policy = AddressPolicy(allowed_hosts=frozenset({"files.example.com"}))

    assert policy.is_host_allowed("files.example.com") is True
    assert policy.is_host_allowed("FILES.example.com.") is True
    assert policy.is_host_allowed("evil.example.com") is False
