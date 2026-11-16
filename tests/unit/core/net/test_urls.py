import pytest

from qumind.core.net.errors import InvalidEgressUrl, InvalidUrlReason
from qumind.core.net.policy import AddressPolicy
from qumind.core.net.urls import validate_url

REJECTED = [
    ("http://example.com/", InvalidUrlReason.SCHEME),
    ("http://", InvalidUrlReason.SCHEME),
    ("ftp://example.com/f", InvalidUrlReason.SCHEME),
    ("file:///etc/passwd", InvalidUrlReason.SCHEME),
    ("data:text/plain;base64,aGk=", InvalidUrlReason.SCHEME),
    ("gopher://example.com/", InvalidUrlReason.SCHEME),
    ("example.com/path", InvalidUrlReason.SCHEME),
    ("https://", InvalidUrlReason.NO_HOST),
    ("https:///path", InvalidUrlReason.NO_HOST),
    ("https://user:pass@example.com/", InvalidUrlReason.USERINFO),
    ("https://user@example.com/", InvalidUrlReason.USERINFO),
    ("https://example.com:8443/", InvalidUrlReason.PORT),
    ("https://127.0.0.1/", InvalidUrlReason.ADDRESS),
    ("https://[::1]/", InvalidUrlReason.ADDRESS),
    ("https://[::ffff:127.0.0.1]/", InvalidUrlReason.ADDRESS),
    ("https://2130706433/", InvalidUrlReason.ADDRESS),
    ("https://0177.0.0.1/", InvalidUrlReason.ADDRESS),
    ("https://0x7f.1/", InvalidUrlReason.ADDRESS),
    ("https://127.1/", InvalidUrlReason.ADDRESS),
    ("https://169.254.169.254/latest/meta-data/", InvalidUrlReason.ADDRESS),
    ("https://xn--/", InvalidUrlReason.MALFORMED),
    ("https://a..b/", InvalidUrlReason.MALFORMED),
    ("https://" + "a" * 64 + ".example.com/", InvalidUrlReason.MALFORMED),
    ("https://" + ".".join(["a" * 60] * 5) + "/", InvalidUrlReason.MALFORMED),
    ("https://-bad.example.com/", InvalidUrlReason.MALFORMED),
    ("https://example.com:0/", InvalidUrlReason.PORT),
    ("https://localhost/", InvalidUrlReason.LOCAL_HOSTNAME),
    ("https://LOCALHOST./", InvalidUrlReason.LOCAL_HOSTNAME),
    ("https://app.localhost/", InvalidUrlReason.LOCAL_HOSTNAME),
    ("https://example.com/" + "a" * 2048, InvalidUrlReason.TOO_LONG),
    ("https://exa mple.com/", InvalidUrlReason.INVALID_CHARACTERS),
    ("https://example.com/a b", InvalidUrlReason.INVALID_CHARACTERS),
    ("https://example.com/a\nb", InvalidUrlReason.INVALID_CHARACTERS),
    ("https://example.com/\x00", InvalidUrlReason.INVALID_CHARACTERS),
    ("https://example.com\\@evil.com/", InvalidUrlReason.INVALID_CHARACTERS),
    ("https://fe80::1%25eth0/", InvalidUrlReason.INVALID_CHARACTERS),
]


@pytest.mark.parametrize(("raw", "reason"), REJECTED)
def test_validate_url_rejects(raw: str, reason: InvalidUrlReason) -> None:
    with pytest.raises(InvalidEgressUrl) as excinfo:
        validate_url(raw, AddressPolicy())

    assert excinfo.value.reason is reason


def test_invalid_url_message_is_client_safe() -> None:
    with pytest.raises(InvalidEgressUrl) as excinfo:
        validate_url("https://10.1.2.3:8443/secret?sig=abc", AddressPolicy())

    text = f"{excinfo.value.message} {excinfo.value.data}"
    assert "10.1.2.3" not in text
    assert "secret" not in text
    assert "sig=abc" not in text


def test_validate_url_accepts_explicit_443_and_strips_fragment() -> None:
    url = validate_url("https://Example.COM:443/a/b?x=1#frag", AddressPolicy())

    assert str(url) == "https://example.com/a/b?x=1"
    assert url.fragment == ""


def test_validate_url_normalizes_trailing_dot_host() -> None:
    assert validate_url("https://example.com./f", AddressPolicy()).host == "example.com"


def test_validate_url_accepts_public_ip_literal() -> None:
    assert validate_url("https://8.8.8.8/f", AddressPolicy()).host == "8.8.8.8"


def test_validate_url_normalizes_public_legacy_ipv4_literal() -> None:
    assert validate_url("https://0x8.8.8.8/f", AddressPolicy()).host == "8.8.8.8"


def test_validate_url_allows_configured_extra_port() -> None:
    policy = AddressPolicy(allowed_ports=frozenset({443, 8443}))

    assert validate_url("https://example.com:8443/", policy).port == 8443


def test_allowed_hosts_list_restricts_when_set() -> None:
    policy = AddressPolicy(allowed_hosts=frozenset({"files.example.com"}))

    assert validate_url("https://files.example.com/a", policy).host == "files.example.com"
    with pytest.raises(InvalidEgressUrl) as excinfo:
        validate_url("https://other.example.com/a", policy)
    assert excinfo.value.reason is InvalidUrlReason.HOST_NOT_ALLOWED
