"""The API also serves the web app's build in production (GAPQUEST_WEB_DIR)."""

import pytest
from fastapi.testclient import TestClient
from gapquest_api import main


@pytest.fixture
def web(tmp_path, monkeypatch):
    build = tmp_path / "dist"
    (build / "_expo" / "static" / "js").mkdir(parents=True)
    (build / "index.html").write_text("<html>app</html>")
    (build / "_expo" / "static" / "js" / "entry-abc.js").write_text("js")
    (tmp_path / "secret.txt").write_text("outside the build")
    monkeypatch.setattr(main, "WEB_DIR", str(build))
    return TestClient(main.app)


def test_serves_index_and_files(web):
    assert web.get("/").text == "<html>app</html>"
    r = web.get("/_expo/static/js/entry-abc.js")
    assert r.text == "js"
    assert "immutable" in r.headers["cache-control"]
    assert web.get("/").headers["cache-control"] == "no-cache"


def test_app_routes_get_index(web):
    r = web.get("/inaturalist", params={"code": "x"})
    assert r.status_code == 200
    assert r.text == "<html>app</html>"


def test_api_routes_win(web):
    assert web.get("/health").json() == {"status": "ok"}
    assert web.get("/v1/nothing-here").status_code == 404


def test_cannot_leave_the_build(web):
    r = web.get("/..%2Fsecret.txt")
    assert "outside the build" not in r.text


def test_off_without_a_build(monkeypatch):
    monkeypatch.setattr(main, "WEB_DIR", None)
    assert TestClient(main.app).get("/").status_code == 404
