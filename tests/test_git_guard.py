"""scripts/git_guard.py: git hooks that refuse private, licensed and raw material."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture
def repo(tmp_path):
    def git(*args, check=False):
        return subprocess.run(["git", *args], cwd=tmp_path, capture_output=True, text=True, check=check)

    git("init", "-q", "-b", "main", check=True)
    git("config", "user.email", "test@example.com", check=True)
    git("config", "user.name", "Test", check=True)
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "git_guard.py", tmp_path / "scripts" / "git_guard.py")
    (tmp_path / ".gitignore").write_text("private/\nlogs/\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("hello\n", encoding="utf-8")
    git("add", "-A", check=True)
    git("commit", "-q", "-m", "init", check=True)
    done = subprocess.run(
        [sys.executable, "scripts/git_guard.py", "install"], cwd=tmp_path, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "leak_terms.txt").write_text("# protected\nSecret Club\n", encoding="utf-8")
    return tmp_path, git


def test_force_added_private_file_cannot_be_committed(repo):
    path, git = repo
    (path / "private" / "rules.py").write_text("X = 1\n", encoding="utf-8")
    git("add", "-f", "private/rules.py", check=True)
    done = git("commit", "-m", "oops")
    assert done.returncode != 0 and "private/rules.py is never versioned" in done.stderr


def test_force_added_ignored_file_cannot_be_committed(repo):
    path, git = repo
    (path / "logs").mkdir()
    (path / "logs" / "run.txt").write_text("log\n", encoding="utf-8")
    git("add", "-f", "logs/run.txt", check=True)
    done = git("commit", "-m", "logs")
    assert done.returncode != 0 and "logs/run.txt is ignored by .gitignore" in done.stderr


def test_protected_terms_are_refused_in_content_and_in_the_message(repo):
    path, git = repo
    (path / "notes.md").write_text("Rules of the secret club\n", encoding="utf-8")
    git("add", "notes.md", check=True)
    assert git("commit", "-m", "notes").returncode != 0
    (path / "notes.md").write_text("Generic notes\n", encoding="utf-8")
    git("add", "notes.md", check=True)
    assert git("commit", "-m", "about the Secret Club").returncode != 0
    assert git("commit", "-m", "generic notes").returncode == 0


def test_api_keys_are_refused_in_content_and_in_the_message(repo):
    path, git = repo
    key = "sk-" + "proj-" + "Zx9" * 12  # built here so that this file holds no key-like string
    (path / "client.py").write_text(f'KEY = "{key}"\n', encoding="utf-8")
    git("add", "client.py", check=True)
    done = git("commit", "-m", "client")
    assert done.returncode != 0 and "look like an API key" in done.stderr and key not in done.stderr
    (path / "client.py").write_text('KEY = os.environ["OPENAI_API_KEY"]  # sk-… masked in messages\n', encoding="utf-8")
    git("add", "client.py", check=True)
    assert git("commit", "-m", f"client with {key}").returncode != 0
    assert git("commit", "-m", "client").returncode == 0


def test_push_of_a_commit_with_raw_data_is_refused(repo, tmp_path_factory):
    path, git = repo
    remote = tmp_path_factory.mktemp("remote")
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git("remote", "add", "origin", str(remote), check=True)
    assert git("push", "-q", "origin", "main").returncode == 0
    (path / "events.parquet").write_bytes(b"PAR1")
    git("add", "events.parquet", check=True)
    assert git("commit", "-m", "data").returncode != 0  # stopped at commit time
    git("commit", "--no-verify", "-q", "-m", "data", check=True)  # bypassed locally on purpose
    done = git("push", "origin", "main")
    assert done.returncode != 0 and "events.parquet is never versioned" in done.stderr


def test_rules_for_paths():
    sys.path.insert(0, str(ROOT / "scripts"))
    import git_guard

    never = [
        "private/x.py",
        ".claude/skills/local-notes/SKILL.md",
        ".env",
        "outputs/a.xml",
        "data/raw/m/e.json",
        "x.MP4",
    ]
    fine = [
        "pap/model/set_pieces.py",
        "data/raw/README.md",
        "data/manifests/5828004.json",
        ".claude/skills/clips/SKILL.md",
    ]
    assert all(git_guard.never_versioned(p) for p in never)
    assert not any(git_guard.never_versioned(p) for p in fine)
