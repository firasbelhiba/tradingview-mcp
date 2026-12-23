"""scripts/deploy.sh's clean-up of old images, run against a fake docker.

The functions are taken from the script itself and run in bash, with
``docker`` stood in by a shell function: nothing here needs docker.

What matters: after a deploy, only this instance's old images go. The
app=tradingview-mcp label is on every image built from the Dockerfile, in
any repository, so a second instance's :previous (its rollback, used by no
container) carries it too and must stay.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "deploy.sh"


def _bash():
    path = shutil.which("bash")
    # On Windows, System32's bash.exe starts WSL, which is not what this needs.
    if not path or any(p in path.lower() for p in ("system32", "windowsapps")):
        return None
    return path


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


def _function(name):
    text = SCRIPT.read_text(encoding="utf-8").replace("\r\n", "\n")
    found = re.search(rf"^{name}\(\) \{{.*?^\}}\n", text, re.S | re.M)
    assert found, f"{name} is not in deploy.sh"
    return found.group(0)


# Images on the fake host:
#   aaa  tradingview-mcp:local                  this instance, running   keep
#   bbb  tradingview-mcp:previous               this instance's rollback keep
#   ccc  tradingview-mcp:old                    an old build             remove
#   ccd  tradingview-mcp:old1 and :old2         an old build, two tags   remove
#   ddd  tvmcp-staging:previous                 another instance's       keep
#   eee  tradingview-mcp:x and tvmcp-staging:local   named elsewhere too keep
#   fff  untagged, labelled                     a dangling build         remove
#   ggg  untagged, no label, our entrypoint     a build from before      remove
#   hhh  untagged, another entrypoint           not ours                 keep
#   iii  tradingview-mcp-staging:previous       a look-alike repository  keep
#   jjj  labelled, gone before it was inspected                          keep
_FAKE_DOCKER = r'''
docker() {
  printf 'docker %s\n' "$*" >> docker.log
  local last="${@: -1}"
  case "$1 $2" in
    "image inspect")
      case "$4" in
        "{{.Id}}") printf 'sha256:aaa\nsha256:bbb\n' ;;
        "{{json .Config.Entrypoint}}")
          case "$last" in
            sha256:fff|sha256:ggg) echo '["tradingview-mcp"]' ;;
            *) echo '["other"]' ;;
          esac ;;
        "{{range .RepoTags}}{{println .}}{{end}}")
          case "$last" in
            sha256:aaa) printf 'tradingview-mcp:local\n' ;;
            sha256:bbb) printf 'tradingview-mcp:previous\n' ;;
            sha256:ccc) printf 'tradingview-mcp:old\n' ;;
            sha256:ccd) printf 'tradingview-mcp:old1\ntradingview-mcp:old2\n' ;;
            sha256:ddd) printf 'tvmcp-staging:previous\n' ;;
            sha256:eee) printf 'tradingview-mcp:x\ntvmcp-staging:local\n' ;;
            sha256:fff|sha256:ggg|sha256:hhh) printf '\n' ;;
            sha256:iii) printf 'tradingview-mcp-staging:previous\n' ;;
            *) echo "Error: No such image: $last" >&2; return 1 ;;
          esac ;;
        *) return 1 ;;
      esac ;;
    "image ls")
      case "$*" in
        *label=*) printf 'sha256:%s\n' aaa bbb ccc ccd ddd eee fff iii jjj ;;
        *dangling=true*) printf 'sha256:%s\n' fff ggg hhh ;;
        *) printf 'sha256:%s\n' aaa bbb ccc ccd ;;
      esac ;;
    "image rm") printf 'RM %s\n' "$3" >> docker.log ;;
    *) return 1 ;;
  esac
}
'''


def _run_cleanup(tmp_path):
    script = "\n".join([
        "set -uo pipefail",
        _FAKE_DOCKER,
        _function("say"),
        _function("only_ours"),
        _function("cleanup_images"),
        'IMAGE="tradingview-mcp:local"',
        'PREVIOUS="tradingview-mcp:previous"',
        'LABEL="app=tradingview-mcp"',
        "cleanup_images",
    ])
    done = subprocess.run([BASH, "-c", script], cwd=tmp_path, capture_output=True,
                          text=True, timeout=60)
    log = (tmp_path / "docker.log").read_text(encoding="utf-8")
    removed = sorted(line.split()[1] for line in log.splitlines() if line.startswith("RM "))
    return done, removed


def test_only_this_instances_old_images_are_removed(tmp_path):
    done, removed = _run_cleanup(tmp_path)
    assert done.returncode == 0, done.stderr
    assert removed == ["sha256:ccc", "sha256:ccd", "sha256:fff", "sha256:ggg"]
    assert "removed 4 old image(s) of this project" in done.stdout


def test_another_instances_rollback_image_stays(tmp_path):
    _, removed = _run_cleanup(tmp_path)
    assert "sha256:ddd" not in removed, "tvmcp-staging:previous is its rollback"
    assert "sha256:eee" not in removed, "named by another repository too"
    assert "sha256:iii" not in removed, "a repository whose name only starts the same"


def test_the_running_image_and_the_rollback_stay(tmp_path):
    _, removed = _run_cleanup(tmp_path)
    assert "sha256:aaa" not in removed and "sha256:bbb" not in removed
    assert "sha256:hhh" not in removed, "another project's untagged build"
    assert "sha256:jjj" not in removed, "an image that could not be inspected"
