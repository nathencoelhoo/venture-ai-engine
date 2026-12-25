"""End-to-end tests for ``venture-ai company ...`` and ``venture-ai radar ...``."""

import asyncio
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from radar_support import FakeWeb, fixture_text, json_ok, make_client, status_only, text_ok
from src import __version__, cli
from src.core.database import Database
from src.radar import cli as radar_cli
from src.radar.http import ThrottledClient

runner = CliRunner()
CONTACT = ["--contact", "analyst@example.com"]


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(radar_cli, "console", Console(width=240, color_system=None))


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never depend on (or leak) a developer's real tokens or contact address."""
    for name in ("GITHUB_TOKEN", "HF_TOKEN", "OPENALEX_API_KEY", "VENTURE_AI_CONTACT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> FakeWeb:
    """A fake internet that replaces the production HTTP client."""
    fake = FakeWeb()

    def factory(contact: str) -> ThrottledClient:
        return make_client(fake)

    monkeypatch.setattr(radar_cli, "make_client", factory)
    return fake


def invoke(db: Path, *args: str, extra: list[str] | None = None) -> tuple[int, str]:
    result = runner.invoke(cli.app, [*args, "--db-path", str(db), *(extra or [])])
    return result.exit_code, result.output


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "radar.duckdb"


def add_acme(db: Path) -> None:
    code, output = invoke(
        db,
        "company",
        "add",
        "Acme AI",
        "--sector",
        "ai_infrastructure",
        "--hf-org",
        "acme-hf",
        "--website",
        "https://acme.ai",
    )
    assert code == 0, output
    code, output = invoke(
        db, "radar", "target", "add", "--company", "Acme AI", "--type", "github_repo", "acme/engine"
    )
    assert code == 0, output


def github_routes(web: FakeWeb, stars: int = 120) -> None:
    repo = {"full_name": "acme/engine", "stargazers_count": stars}
    web.route("api.github.com", "/repos/acme/engine", json_ok(repo))
    web.route("api.github.com", "/repos/acme/engine/stargazers", json_ok([]))


def hf_routes(web: FakeWeb) -> None:
    web.route("huggingface.co", "/api/models", text_ok(fixture_text("hf_models.json")))
    web.route("huggingface.co", "/api/datasets", text_ok(fixture_text("hf_datasets.json")))


# --------------------------------------------------------------------------------------
# company and target
# --------------------------------------------------------------------------------------


def test_help_lists_the_new_command_groups() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert "company" in result.output
    assert "radar" in result.output
    radar_help = runner.invoke(cli.app, ["radar", "--help"])
    commands = ("run", "signals", "runs", "score", "discover", "candidates", "confirm", "reject")
    for command in commands:
        assert command in radar_help.output


def test_company_add_and_list(db_path: Path) -> None:
    code, output = invoke(
        db_path, "company", "add", "Acme AI", "--github-org", "acme-ai", "--sec-cik", "1234567"
    )
    assert code == 0, output
    assert "added" in output

    code, output = invoke(db_path, "company", "add", "Acme AI")
    assert code == 0
    assert "already exists" in output

    code, output = invoke(db_path, "company", "list")
    assert code == 0
    assert "Acme AI" in output
    assert "acme-ai" in output
    assert "0001234567" in output  # the CIK is stored zero-padded


@pytest.mark.parametrize(
    "args",
    [
        ["company", "add", "X", "--sector", "crypto"],
        ["company", "add", "X", "--stage", "ipo_2"],
        ["company", "add", "X", "--sec-cik", "abc"],
    ],
)
def test_company_add_rejects_invalid_options(db_path: Path, args: list[str]) -> None:
    code, _ = invoke(db_path, *args)
    assert code == 2


def test_target_add_validates_and_is_idempotent(db_path: Path) -> None:
    invoke(db_path, "company", "add", "Acme AI")
    base = ["radar", "target", "add", "--company", "Acme AI"]

    code, output = invoke(db_path, *base, "--type", "github_repo", "acme/engine")
    assert code == 0 and "added" in output
    code, output = invoke(db_path, *base, "--type", "github_repo", "acme/engine")
    assert code == 0 and "already registered" in output
    code, output = invoke(db_path, *base, "--type", "sec_cik", "42")
    assert code == 0 and "added" in output

    assert invoke(db_path, *base, "--type", "github_repo", "not-a-repo")[0] == 2
    assert invoke(db_path, *base, "--type", "twitter", "x")[0] == 2
    assert invoke(db_path, *base, "--type", "sec_cik", "abc")[0] == 2

    code, output = invoke(
        db_path, "radar", "target", "add", "--company", "Ghost", "--type", "arxiv_query", "all:x"
    )
    assert code == 1
    assert "unknown company" in output


# --------------------------------------------------------------------------------------
# radar run
# --------------------------------------------------------------------------------------


def test_run_requires_a_contact_email(db_path: Path, web: FakeWeb) -> None:
    add_acme(db_path)
    code, output = invoke(db_path, "radar", "run")
    assert code == 1
    assert "contact email" in output
    assert web.requests == []

    code, output = invoke(db_path, "radar", "run", extra=["--contact", "not-an-email"])
    assert code == 1


def test_run_collects_signals_and_the_other_commands_report_them(
    db_path: Path, web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")  # star velocity needs authentication
    add_acme(db_path)
    github_routes(web)
    hf_routes(web)

    code, output = invoke(db_path, "radar", "run", extra=CONTACT)
    assert code == 0, output
    assert "Radar run" in output
    assert "ok" in output
    assert "skipped" in output  # no arXiv queries / SEC CIK configured

    with Database(db_path) as db:
        types = sorted(
            row[0] for row in db.conn.execute("SELECT DISTINCT signal_type FROM signals").fetchall()
        )
    assert types == [
        "github_stars",
        "github_stars_velocity",
        "hf_downloads",
        "hf_likes",
    ]

    code, output = invoke(db_path, "radar", "signals", "--company", "Acme AI")
    assert code == 0
    assert "github_stars" in output
    assert "acme/engine" in output
    assert "models/meridian/meridian-7b" in output
    assert "182.0K" in output  # compact number formatting

    code, output = invoke(db_path, "radar", "runs")
    assert code == 0
    assert "github" in output and "huggingface" in output

    code, output = invoke(db_path, "radar", "score", extra=["--explain"])
    assert code == 0, output
    assert "Radar score (v1)" in output
    assert "Score components" in output
    assert "n/a" in output  # a single company has nothing to be ranked against
    assert "fewer than 3 companies" in output


def test_run_can_be_limited_by_source_and_company(db_path: Path, web: FakeWeb) -> None:
    add_acme(db_path)
    invoke(db_path, "company", "add", "Other Co", "--github-org", "other")
    github_routes(web)
    code, output = invoke(
        db_path,
        "radar",
        "run",
        extra=[*CONTACT, "--source", "github", "--company", "Acme AI"],
    )
    assert code == 0, output
    assert web.calls("huggingface.co") == []
    assert "Other Co" not in output


def test_run_rejects_unknown_sources_and_companies(db_path: Path, web: FakeWeb) -> None:
    add_acme(db_path)
    assert invoke(db_path, "radar", "run", extra=[*CONTACT, "--source", "twitter"])[0] == 2
    code, output = invoke(db_path, "radar", "run", extra=[*CONTACT, "--company", "Nobody"])
    assert code == 1
    assert "unknown company" in output


def test_run_exits_non_zero_when_a_collector_fails(
    db_path: Path, web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    add_acme(db_path)
    github_routes(web)
    web.route("huggingface.co", "/api/models", status_only(401))
    code, output = invoke(db_path, "radar", "run", extra=CONTACT)
    assert code == 1
    assert "failed" in output
    with Database(db_path) as db:
        assert db.count("signals") == 2  # github still succeeded
    _, runs = invoke(db_path, "radar", "runs")
    assert "HttpStatusError" in runs


def test_without_a_github_token_stars_are_kept_and_velocity_is_skipped(
    db_path: Path, web: FakeWeb
) -> None:
    """GitHub answers 401 to anonymous stargazer requests (seen in a real run)."""
    add_acme(db_path)
    github_routes(web)
    code, output = invoke(db_path, "radar", "run", extra=[*CONTACT, "--source", "github"])
    assert code == 0, output
    assert web.calls("api.github.com", "/repos/acme/engine/stargazers") == []
    with Database(db_path) as db:
        types = [r[0] for r in db.conn.execute("SELECT signal_type FROM signals").fetchall()]
    assert types == ["github_stars"]
    assert "set GITHUB_TOKEN" in output  # the run log tells the user how to fix it
    assert "set GITHUB_TOKEN" in invoke(db_path, "radar", "runs")[1]


def test_with_a_github_token_velocity_is_attempted(
    db_path: Path, web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    add_acme(db_path)
    github_routes(web)
    code, output = invoke(db_path, "radar", "run", extra=[*CONTACT, "--source", "github"])
    assert code == 0, output
    assert web.calls("api.github.com", "/repos/acme/engine/stargazers") != []  # velocity attempted
    with Database(db_path) as db:
        types = sorted(r[0] for r in db.conn.execute("SELECT signal_type FROM signals").fetchall())
    assert types == ["github_stars", "github_stars_velocity"]


def test_run_with_no_companies_says_so(db_path: Path, web: FakeWeb) -> None:
    code, output = invoke(db_path, "radar", "run", extra=CONTACT)
    assert code == 0
    assert "No companies to run" in output


def test_run_reads_the_contact_from_the_environment(
    db_path: Path, web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_acme(db_path)
    github_routes(web)
    monkeypatch.setenv("VENTURE_AI_CONTACT", "env@example.com")
    code, output = invoke(db_path, "radar", "run", extra=["--source", "github"])
    assert code == 0, output


def test_score_and_signals_on_an_empty_database(db_path: Path) -> None:
    code, output = invoke(db_path, "radar", "score")
    assert code == 0
    assert "No scoreable signals" in output
    code, output = invoke(db_path, "radar", "signals")
    assert code == 0
    assert "Latest signals" in output


def test_score_ranks_several_companies(db_path: Path, web: FakeWeb) -> None:
    invoke(db_path, "company", "add", "Alpha")
    invoke(db_path, "company", "add", "Bravo")
    invoke(db_path, "company", "add", "Charlie")
    for name, repo, stars in (("Alpha", "a/a", 10), ("Bravo", "b/b", 500), ("Charlie", "c/c", 90)):
        invoke(db_path, "radar", "target", "add", "--company", name, "--type", "github_repo", repo)
        web.route(
            "api.github.com",
            f"/repos/{repo}",
            json_ok({"full_name": repo, "stargazers_count": stars}),
        )
        web.route("api.github.com", f"/repos/{repo}/stargazers", json_ok([]))
    code, output = invoke(db_path, "radar", "run", extra=[*CONTACT, "--source", "github"])
    assert code == 0, output

    code, output = invoke(db_path, "radar", "score")
    assert code == 0
    assert "fewer than 3" not in output
    order = [output.index(name) for name in ("Bravo", "Charlie", "Alpha")]
    assert order == sorted(order)  # best first


# --------------------------------------------------------------------------------------
# discover / candidates / confirm / reject
# --------------------------------------------------------------------------------------


def discovery_routes(web: FakeWeb) -> None:
    web.route("api.github.com", "/search/users", json_ok({"items": [{"login": "acme-ai"}]}))
    web.route(
        "api.github.com",
        "/orgs/acme-ai",
        json_ok({"name": "Acme AI", "blog": "https://www.acme.ai"}),
    )


def test_discovery_queue_review_and_confirm_workflow(db_path: Path, web: FakeWeb) -> None:
    add_acme(db_path)
    discovery_routes(web)

    code, output = invoke(db_path, "radar", "discover", "--company", "Acme AI", extra=CONTACT)
    assert code == 0, output
    assert "Queued 1 new candidate" in output

    code, output = invoke(db_path, "radar", "discover", "--company", "Acme AI", extra=CONTACT)
    assert "Queued 0 new candidate" in output  # re-discovery never duplicates

    code, output = invoke(db_path, "radar", "candidates")
    assert code == 0
    assert "acme-ai" in output and "github_org" in output and "pending" in output

    code, output = invoke(db_path, "radar", "confirm", "1")
    assert code == 0, output
    assert "Confirmed candidate 1" in output

    assert "pending" not in invoke(db_path, "radar", "candidates")[1].split("Why")[-1]
    code, output = invoke(db_path, "radar", "candidates", extra=["--status", "confirmed"])
    assert "confirmed" in output

    code, output = invoke(db_path, "radar", "confirm", "1")  # already resolved
    assert code == 1
    assert "already confirmed" in output

    with Database(db_path) as db:
        targets = db.query_df("SELECT target_type, value FROM radar_targets ORDER BY id").rows()
    assert ("github_org", "acme-ai") in targets


def test_reject_and_error_paths(db_path: Path, web: FakeWeb) -> None:
    add_acme(db_path)
    discovery_routes(web)
    invoke(db_path, "radar", "discover", "--company", "Acme AI", extra=CONTACT)

    code, output = invoke(db_path, "radar", "reject", "1")
    assert code == 0
    assert "Rejected candidate 1" in output
    assert invoke(db_path, "radar", "confirm", "99")[0] == 1
    assert invoke(db_path, "radar", "candidates", extra=["--status", "bogus"])[0] == 2
    code, output = invoke(db_path, "radar", "discover", "--company", "Ghost", extra=CONTACT)
    assert code == 1
    assert "unknown company" in output
    assert invoke(db_path, "radar", "discover", "--company", "Acme AI")[0] == 1  # no contact


# --------------------------------------------------------------------------------------
# The production client factory
# --------------------------------------------------------------------------------------


def test_production_client_scopes_credentials_and_identifies_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    web = FakeWeb()
    for host, path in (
        ("api.github.com", "/x"),
        ("huggingface.co", "/x"),
        ("export.arxiv.org", "/x"),
        ("data.sec.gov", "/x"),
    ):
        web.route(host, path, json_ok({}))

    async def scenario() -> None:
        async with radar_cli.make_client("me@example.com", transport=web.transport()) as client:
            for host in ("api.github.com", "huggingface.co", "export.arxiv.org", "data.sec.gov"):
                await client.get_json(f"https://{host}/x")

    asyncio.run(scenario())
    auth = {r.url.host: r.headers.get("authorization") for r in web.requests}
    assert auth == {
        "api.github.com": "Bearer gh-secret",
        "huggingface.co": "Bearer hf-secret",
        "export.arxiv.org": None,
        "data.sec.gov": None,
    }
    for request in web.requests:
        assert request.headers["user-agent"] == f"AlphaGraph-AI/{__version__} me@example.com"
    github = web.calls("api.github.com")[0]
    assert github.headers["x-github-api-version"] == "2022-11-28"


def test_production_client_works_without_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    web = FakeWeb()
    web.route("api.github.com", "/x", json_ok({}))

    async def scenario() -> None:
        async with radar_cli.make_client("me@example.com", transport=web.transport()) as client:
            await client.get_json("https://api.github.com/x")

    asyncio.run(scenario())
    assert "authorization" not in web.requests[0].headers
