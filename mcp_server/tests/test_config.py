import pytest

from config import ConfigError, check_backend_url, check_bind_host, load_settings


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000", "http://localhost:8000/", "http://[::1]:8000"])
def test_local_backend_urls_are_accepted(url):
    assert check_backend_url(url) == url.rstrip("/")


@pytest.mark.parametrize("url", ["https://example.com", "http://192.168.1.20:8000", "http://0.0.0.0:8000", "ftp://localhost", "localhost:8000"])
def test_other_backend_urls_are_refused(url):
    with pytest.raises(ConfigError):
        check_backend_url(url)


def test_compose_host_name_only_inside_the_container():
    with pytest.raises(ConfigError):
        check_backend_url("http://backend:8000")
    assert check_backend_url("http://backend:8000", in_container=True) == "http://backend:8000"


def test_bind_host_must_be_loopback_outside_the_container():
    assert check_bind_host("127.0.0.1") == "127.0.0.1"
    for host in ("0.0.0.0", "192.168.1.20", "::"):
        with pytest.raises(ConfigError):
            check_bind_host(host)
    assert check_bind_host("0.0.0.0", in_container=True) == "0.0.0.0"
    with pytest.raises(ConfigError):
        check_bind_host("192.168.1.20", in_container=True)


def test_defaults_bind_to_loopback():
    settings = load_settings({})
    assert settings.bind_host == "127.0.0.1"
    assert settings.backend_url == "http://127.0.0.1:8000"
    assert settings.allowed_hosts == ["127.0.0.1:8001", "localhost:8001", "[::1]:8001"]
    assert settings.allowed_origins[0] == "http://127.0.0.1:8001"


def test_container_settings_as_in_the_docker_image():
    settings = load_settings({"MCP_IN_CONTAINER": "1", "MCP_BIND_HOST": "0.0.0.0", "BACKEND_URL": "http://backend:8000"})
    assert settings.bind_host == "0.0.0.0" and settings.backend_url == "http://backend:8000"


def test_public_port_sets_the_allowed_host_header():
    settings = load_settings({"MCP_PUBLIC_PORT": "9001"})
    assert settings.port == 8001
    assert settings.allowed_hosts[0] == "127.0.0.1:9001"


@pytest.mark.parametrize("name", ["MCP_PORT", "MCP_PUBLIC_PORT"])
def test_bad_port_is_refused(name):
    with pytest.raises(ConfigError):
        load_settings({name: "abc"})
