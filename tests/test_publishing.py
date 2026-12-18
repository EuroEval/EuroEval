"""Tests for stable-version publishing safeguards."""

import json
import re
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

import pytest

from scripts import versioning
from scripts.versioning import get_release_notes, validate_stable_version

CHANGELOG = "## [v18.4.0] - 2026-11-06\n\n### Added\n\n- Release notes\n"


def test_create_github_release_creates_exact_changelog_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Create a missing release with exactly the matching changelog section."""
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    calls: list[list[str]] = []

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Fake git and gh without network access.

        Returns:
            The simulated command result.
        """
        calls.append(args)
        if args[0] == "git":
            return subprocess.CompletedProcess(args, 0, stdout="tag", stderr="")
        if args[1] == "api":
            return subprocess.CompletedProcess(
                args,
                1,
                stdout='{"message":"Not Found","status":404}',
                stderr="gh: Not Found (HTTP 404)",
            )
        if args[1:3] == ["release", "create"]:
            notes_path = Path(args[args.index("--notes-file") + 1])
            assert (
                notes_path.read_text(encoding="utf-8") == "### Added\n\n- Release notes"
            )
            assert not (tmp_path / ".release-notes.tmp").exists()
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        pytest.fail(f"Unexpected command: {args}")

    monkeypatch.setattr(versioning.subprocess, "run", run)
    assert versioning.create_github_release(version="18.4.0")
    create_call = next(call for call in calls if call[1:3] == ["release", "create"])
    assert create_call[create_call.index("--repo") + 1] == "EuroEval/EuroEval"


def test_existing_release_is_compared_exactly_after_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leave an identical release unchanged and reject a race-created conflict."""
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    release = {"name": "v18.4.0", "body": "### Added\n\n- Release notes"}

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if args[0] == "git":
            return subprocess.CompletedProcess(args, 0, stdout="tag", stderr="")
        return subprocess.CompletedProcess(
            args, 0, stdout=json.dumps(release), stderr=""
        )

    monkeypatch.setattr(versioning.subprocess, "run", run)
    assert not versioning.create_github_release(version="18.4.0")
    release["body"] = "different"
    with pytest.raises(RuntimeError, match="conflicting"):
        versioning.create_github_release(version="18.4.0")


def test_get_release_notes_preserves_section_content() -> None:
    """Extract only the requested changelog body without altering its contents."""
    changelog = (
        "## [v18.4.0] - 2026-11-06\n\n### Added\n\n- Exact **notes** ✨  \n"
        "\n## [v18.3.0] - 2026-10-08\n\nOlder notes\n"
    )
    assert get_release_notes(version="18.4.0", changelog=changelog) == (
        "### Added\n\n- Exact **notes** ✨  "
    )


@pytest.mark.parametrize(
    "changelog",
    ["## [v18.4.0] - date\n\n## [v18.3.0] - date\n", "## [v18.4.0] - date\n\n"],
)
def test_get_release_notes_rejects_duplicate_or_empty_sections(changelog: str) -> None:
    """Require one nonempty matching changelog section."""
    with pytest.raises(RuntimeError):
        get_release_notes(version="18.4.0", changelog=changelog)


@pytest.mark.parametrize("target", ["publish", "publish-euroeval", "publish-scandeval"])
@pytest.mark.parametrize("version", ["18.4.0.dev", "18.4.0.dev0", "18.4.0.dev1"])
def test_make_publish_rejects_development_metadata_before_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, version: str
) -> None:
    """Run the real version guard before any build or source mutations.

    Args:
        tmp_path:
            Temporary project directory.
        monkeypatch:
            Isolated environment fixture.
        target:
            Publishing entry point to exercise.
        version:
            Development version that must never be uploaded.
    """
    source = Path(__file__).parents[1]
    shutil.copy(source / "makefile", tmp_path / "makefile")
    script = tmp_path / "src/scripts/versioning.py"
    script.parent.mkdir(parents=True)
    shutil.copy(source / "src/scripts/versioning.py", script)
    package = tmp_path / "src/euroeval"
    package.mkdir()
    original = f'[project]\nname = "EuroEval"\nversion = "{version}"\n'
    (tmp_path / "pyproject.toml").write_text(original, encoding="utf-8")
    shutil.copytree(source / "src/euroeval_shared", tmp_path / "src/euroeval_shared")
    for directory in ("build", "dist"):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / "sentinel").write_text("keep", encoding="utf-8")
    fake_bin = tmp_path / ".local/bin"
    fake_bin.mkdir(parents=True)
    uv = fake_bin / "uv"
    uv.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "assert sys.argv[1:3] == ['run', 'src/scripts/versioning.py']\n"
        "assert sys.argv[3] in ('--validate-publish', '--validate-stable')\n"
        "os.execv(sys.executable, [sys.executable, *sys.argv[2:]])\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")
    monkeypatch.setenv("EUROEVAL_PYPI_API_TOKEN", "fake")
    monkeypatch.setenv("SCANDEVAL_PYPI_API_TOKEN", "fake")

    result = subprocess.run(
        ["make", "-j2", target], cwd=tmp_path, capture_output=True, text=True
    )

    assert result.returncode != 0
    assert "Refusing to publish non-canonical stable version" in result.stderr
    assert (tmp_path / "pyproject.toml").read_text(encoding="utf-8") == original
    assert package.is_dir()
    assert not (tmp_path / "src/scandeval").exists()
    for directory in ("build", "dist"):
        assert (tmp_path / directory / "sentinel").read_text(encoding="utf-8") == "keep"


def test_publish_wrapper_orders_all_stages_and_stops_on_release_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep release-stage ordering under -j and stop after release errors."""
    shutil.copy(Path(__file__).parents[1] / "makefile", tmp_path / "makefile")
    (tmp_path / "src/euroeval").mkdir(parents=True)
    (tmp_path / "src/euroeval/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "EuroEval"\nversion = "18.4.0"\n', encoding="utf-8"
    )
    fake_bin = tmp_path / ".local/bin"
    fake_bin.mkdir(parents=True)
    log = tmp_path / "commands.log"
    uv = fake_bin / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'case "$*" in *get_project_version*) echo 18.4.0; exit 0 ;; esac\n'
        'echo "uv $*" >> "$COMMAND_LOG"\n'
        'case "$*" in *build_pages_frontend.py*|*deploy_pages_frontend.py*) '
        '[ "$FAIL_FRONTEND" != yes ] || exit 1 ;; esac\n'
        'if [ "$1" = publish ]; then\n'
        '  echo "package $(grep name pyproject.toml)" >> "$COMMAND_LOG"\n'
        "fi\n"
        'case "$*" in *--release-only*) [ "$FAIL_RELEASE" != yes ] ;; esac\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")
    monkeypatch.setenv("COMMAND_LOG", str(log))
    monkeypatch.setenv("EUROEVAL_PYPI_API_TOKEN", "fake")
    monkeypatch.setenv("SCANDEVAL_PYPI_API_TOKEN", "fake")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "fake")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "fake")
    monkeypatch.setenv("CLOUDFLARE_PAGES_PROJECT", "euroeval")

    result = subprocess.run(
        ["make", "-j2", "publish"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Published!" in result.stdout
    commands = log.read_text(encoding="utf-8").splitlines()
    release = next(i for i, line in enumerate(commands) if "--release-only" in line)
    euro = next(
        i for i, line in enumerate(commands) if 'package name = "EuroEval"' in line
    )
    scandeval = next(
        i for i, line in enumerate(commands) if 'package name = "ScandEval"' in line
    )
    dev = next(i for i, line in enumerate(commands) if "--add-dev" in line)
    frontend = next(
        i for i, line in enumerate(commands) if "deploy_pages_frontend.py" in line
    )
    assert euro < scandeval < release < frontend < dev
    assert not any("sync-production-version" in line for line in commands)
    assert "--release-only 18.4.0" in commands[release]
    assert (tmp_path / "src/euroeval").is_dir()
    assert not (tmp_path / "src/scandeval").exists()

    log.unlink()
    monkeypatch.setenv("FAIL_RELEASE", "yes")
    failed = subprocess.run(
        ["make", "-j2", "publish"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    failure_commands = log.read_text(encoding="utf-8")
    assert "--add-dev" not in failure_commands
    assert "deploy_pages_frontend.py" not in failure_commands
    assert "Published!" not in failed.stdout

    log.unlink()
    monkeypatch.delenv("FAIL_RELEASE")
    monkeypatch.setenv("FAIL_FRONTEND", "yes")
    failed_frontend = subprocess.run(
        ["make", "-j2", "publish"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed_frontend.returncode != 0
    failed_frontend_commands = log.read_text(encoding="utf-8")
    assert "--add-dev" not in failed_frontend_commands
    assert "Published!" not in failed_frontend.stdout

    monkeypatch.delenv("FAIL_FRONTEND")
    log.unlink()
    parallel_goals = subprocess.run(
        ["make", "-j2", "publish-euroeval", "add-dev-version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert parallel_goals.returncode == 0, parallel_goals.stderr
    parallel_commands = log.read_text(encoding="utf-8").splitlines()
    package_upload = next(
        i
        for i, line in enumerate(parallel_commands)
        if 'package name = "EuroEval"' in line
    )
    dev_update = next(
        i for i, line in enumerate(parallel_commands) if "--add-dev" in line
    )
    assert package_upload < dev_update

    log.unlink()
    package_goals = subprocess.run(
        ["make", "-j2", "publish-euroeval", "publish-scandeval"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert package_goals.returncode == 0, package_goals.stderr
    package_commands = log.read_text(encoding="utf-8").splitlines()
    euro_upload = next(
        i
        for i, line in enumerate(package_commands)
        if 'package name = "EuroEval"' in line
    )
    scand_upload = next(
        i
        for i, line in enumerate(package_commands)
        if 'package name = "ScandEval"' in line
    )
    assert euro_upload < scand_upload


def test_release_checks_propagate_api_and_tag_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject absent tags and do not mistake auth or network failures for 404s."""
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def absent_tag(
        args: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 2, stdout="", stderr="")

    monkeypatch.setattr(versioning.subprocess, "run", absent_tag)
    with pytest.raises(RuntimeError, match="Remote tag"):
        versioning.preflight_release(version="18.4.0")

    def api_failure(
        args: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if args[0] == "git":
            return subprocess.CompletedProcess(args, 0, stdout="tag", stderr="")
        return subprocess.CompletedProcess(
            args, 1, stdout="", stderr="authentication failed"
        )

    monkeypatch.setattr(versioning.subprocess, "run", api_failure)
    with pytest.raises(RuntimeError, match="authentication failed"):
        versioning.preflight_release(version="18.4.0")


def test_scandeval_make_target_builds_wheel_with_both_cli_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Build ScandEval metadata without mutating the source project."""
    source = Path(__file__).parents[1]
    shutil.copy(source / "makefile", tmp_path / "makefile")
    shutil.copy(source / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copy(source / "README.md", tmp_path / "README.md")
    shutil.copy(source / "LICENSE", tmp_path / "LICENSE")
    shutil.copytree(source / "src/euroeval", tmp_path / "src/euroeval")
    shutil.copytree(source / "src/euroeval_worker", tmp_path / "src/euroeval_worker")
    shutil.copytree(source / "src/euroeval_shared", tmp_path / "src/euroeval_shared")
    (tmp_path / "src/scripts").mkdir()
    shutil.copy(
        source / "src/scripts/versioning.py", tmp_path / "src/scripts/versioning.py"
    )
    project_file = tmp_path / "pyproject.toml"
    original_project = project_file.read_bytes()
    project_text = original_project.decode(encoding="utf-8")
    project_text = re.sub(
        r'(?m)^(version\s*=\s*)"[^"]+"$', r'\g<1>"1.2.3"', project_text, count=1
    )
    project_file.write_text(project_text, encoding="utf-8")
    original_project = project_file.read_bytes()
    real_uv = shutil.which("uv")
    assert real_uv is not None
    cache = subprocess.run(
        [real_uv, "cache", "dir"], capture_output=True, text=True, check=True
    ).stdout.strip()
    home = tmp_path / "home"
    fake_bin = home / ".local/bin"
    fake_bin.mkdir(parents=True)
    upload_log = tmp_path / "uploads.txt"
    (fake_bin / "uv").write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "if sys.argv[1] == 'publish':\n"
        "    if os.environ.get('ALLOW_FAKE_UPLOAD') != 'yes': raise SystemExit(91)\n"
        f"    open({str(upload_log)!r}, 'a').write('intercepted\\n')\n"
        "    raise SystemExit(os.environ.get('FAIL_UPLOAD') == 'yes')\n"
        "if sys.argv[1] == 'build' and os.environ.get('FAIL_BUILD') == 'yes':\n"
        "    raise SystemExit(92)\n"
        "else:\n"
        f"    os.execv({real_uv!r}, [{real_uv!r}, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    (fake_bin / "uv").chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")
    monkeypatch.setenv("UV_CACHE_DIR", cache)
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(Path(sys.prefix)))
    monkeypatch.setenv("UV_NO_SYNC", "1")
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    monkeypatch.setenv("EUROEVAL_PYPI_API_TOKEN", "dummy-token")
    monkeypatch.setenv("SCANDEVAL_PYPI_API_TOKEN", "dummy-token")
    monkeypatch.setenv("ALLOW_FAKE_UPLOAD", "yes")
    monkeypatch.chdir(tmp_path)

    result = subprocess.run(
        ["make", "publish-scandeval"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
    wheel = next((tmp_path / "dist").glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        files = set(archive.namelist())
        metadata_path = next(
            name for name in files if name.endswith(".dist-info/METADATA")
        )
        metadata = archive.read(metadata_path).decode(encoding="utf-8")
        assert "Name: ScandEval\n" in metadata
        entry_path = next(
            name for name in files if name.endswith(".dist-info/entry_points.txt")
        )
        entry_points = archive.read(entry_path).decode(encoding="utf-8")
        assert "euroeval/cli.py" in files
        assert "euroeval_worker/cli.py" in files
        assert "scandeval = euroeval.cli:benchmark" in entry_points
        assert "euroeval = euroeval.cli:benchmark" in entry_points
        assert "euroeval-worker = euroeval_worker.cli:main" in entry_points
    assert upload_log.read_text(encoding="utf-8").strip() == "intercepted"

    runtime_env = tmp_path / "runtime-env"
    subprocess.run(
        [sys.executable, "-m", "venv", str(runtime_env)], check=True, timeout=120
    )
    runtime_python = runtime_env / "bin/python"
    runtime_site = subprocess.run(
        [
            str(runtime_python),
            "-I",
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    ).stdout.strip()
    runtime_site_path = Path(runtime_site)
    prepared_site = Path(sysconfig.get_paths()["purelib"])
    for dependency in prepared_site.iterdir():
        if dependency.name.lower().startswith(("euroeval", "scandeval")):
            continue
        if dependency.suffix == ".pth":
            continue
        destination = runtime_site_path / dependency.name
        if not destination.exists():
            destination.symlink_to(dependency, target_is_directory=dependency.is_dir())
    subprocess.run(
        [
            str(runtime_python),
            "-I",
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            str(wheel),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    runtime_check = subprocess.run(
        [
            str(runtime_python),
            "-I",
            "-c",
            "import importlib.metadata as m; "
            "assert m.version('ScandEval') == '1.2.3'; "
            "from euroeval_shared import resolve_model_metadata; "
            "assert resolve_model_metadata(pipeline_tag=None, "
            "config={'architectures': ['LlamaForCausalLM'], "
            "'model_type': 'llama'}).model_type == 'generative'; "
            "assert not any(d.metadata['Name'].lower() == 'euroeval' "
            "for d in m.distributions())",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert runtime_check.returncode == 0, runtime_check.stderr
    subprocess.run(
        [
            str(runtime_python),
            "-I",
            "-c",
            "import euroeval; assert euroeval.__version__ == '1.2.3'",
        ],
        check=True,
        timeout=120,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [str(runtime_python), "-I", str(runtime_env / "bin/scandeval"), "--help"],
        check=True,
        timeout=120,
        capture_output=True,
        text=True,
    )

    assert project_file.read_bytes() == original_project
    assert (tmp_path / "src/euroeval").is_dir()
    assert (tmp_path / "src/euroeval_worker").is_dir()

    for failure in ("FAIL_BUILD", "FAIL_UPLOAD"):
        monkeypatch.setenv(failure, "yes")
        failed = subprocess.run(
            ["make", "publish-scandeval"], capture_output=True, text=True, check=False
        )
        assert failed.returncode != 0
        assert project_file.read_bytes() == original_project
        assert (tmp_path / "src/euroeval").is_dir()
        assert (tmp_path / "src/euroeval_worker").is_dir()
        monkeypatch.delenv(failure)

    development_project = project_text.replace(
        'version = "1.2.3"', 'version = "1.2.3.dev"'
    )
    project_file.write_text(development_project, encoding="utf-8")
    sentinel = tmp_path / "dist/sentinel"
    sentinel.write_text("kept", encoding="utf-8")
    previous_uploads = upload_log.read_bytes()
    for target in ("publish-euroeval", "publish-scandeval"):
        blocked = subprocess.run(
            ["make", target], capture_output=True, text=True, check=False
        )
        assert blocked.returncode != 0
        assert project_file.read_text(encoding="utf-8") == development_project
        assert sentinel.read_text(encoding="utf-8") == "kept"
        assert upload_log.read_bytes() == previous_uploads
        assert (tmp_path / "src/euroeval").is_dir()
        assert (tmp_path / "src/euroeval_worker").is_dir()


@pytest.mark.parametrize(
    "version",
    [
        "1.2.3.dev",
        "1.2.3.dev0",
        "1.2.3.dev1",
        "1.2.3rc1",
        "1.2.3.post1",
        "1.2.3+local",
        "01.2.3",
        "1.2",
    ],
)
def test_validate_stable_version_rejects_noncanonical_versions(version: str) -> None:
    """Reject prerelease, local, malformed, and noncanonical versions."""
    with pytest.raises(RuntimeError, match="Expected MAJOR.MINOR.PATCH"):
        validate_stable_version(version=version)
