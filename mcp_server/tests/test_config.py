import pytest

from config import ConfigError, check_backend_url, load_settings


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "http://localhost:8000/", "http://backend:8000", "http://[::1]:8000"])
def test_local_backend_urls_are_accepted(url):
    assert check_backend_url(url) == url.rstrip("/")


@pytest.mark.parametrize("url", ["https://example.com", "http://192.168.1.20:8000", "http://0.0.0.0:8000", "ftp://localhost", "localhost:8000"])
def test_other_backend_urls_are_refused(url):
    with pytest.raises(ConfigError):
        check_backend_url(url)


def test_defaults_bind_to_loopback():
    settings = load_settings({})
    assert settings.bind_host == "127.0.0.1"
    assert settings.backend_url == "http://127.0.0.1:8000"
    assert settings.allowed_hosts == ["127.0.0.1:8001", "localhost:8001", "[::1]:8001"]
    assert settings.allowed_origins[0] == "http://127.0.0.1:8001"


def test_bad_port_is_refused():
    with pytest.raises(ConfigError):
        load_settings({"MCP_PORT": "abc"})
