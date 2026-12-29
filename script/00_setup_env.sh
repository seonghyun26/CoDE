#!/usr/bin/env bash
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_common.sh"

FORCE=""
if [[ ${1:-} == --rebuild ]]; then
    shift
    [[ $# -eq 1 ]] || die "--rebuild needs one explicit environment name"
    case "$1" in
        voxbind|voxeval) ;;
        *) die "Cannot rebuild target '$1'" ;;
    esac
    FORCE=1
fi
TARGETS=("$@"); [ ${#TARGETS[@]} -eq 0 ] && TARGETS=(voxbind voxeval mmseqs)

[ -n "$CONDA_LAUNCHER" ] || die "no conda/mamba/micromamba found. Install Miniforge first: https://github.com/conda-forge/miniforge"
log "using conda launcher: $CONDA_LAUNCHER"

_env_exists() { env_python "$1" >/dev/null 2>&1; }

_maybe_drop() {  # remove env if FORCE set
    local env="$1"
    if _env_exists "$env" && [ -n "$FORCE" ]; then
        log "FORCE: removing existing env '$env'"
        "$CONDA_LAUNCHER" env remove -y -n "$env" || die "Failed to remove named environment $env"
    fi
}

_install_from_condalock() {  # _install_from_condalock <env> <lockfile>
    local env="$1" lock="$2"
    local -a cl
    if command -v conda-lock >/dev/null 2>&1; then
        cl=(conda-lock)
    elif env_python _condalock >/dev/null 2>&1; then
        cl=("$CONDA_LAUNCHER" run -n _condalock conda-lock)
    else
        die "conda-lock not found — install it first: pip install conda-lock   (or: $CONDA_LAUNCHER create -y -n _condalock -c conda-forge conda-lock)"
    fi
    local solver=(--no-mamba --conda "$CONDA_LAUNCHER")
    case "$CONDA_LAUNCHER" in
        *micromamba) solver=(--micromamba) ;;
        *mamba) solver=(--mamba) ;;
    esac
    "${cl[@]}" install "${solver[@]}" -n "$env" "$lock" || die "$env conda-lock install failed"
}

install_mmseqs() {
    local prefix="$REPO_ROOT/task1-affinity_regression/baselines/_tools/mmseqs"
    if [[ ! -x "$prefix/bin/mmseqs" ]]; then
        "$CONDA_LAUNCHER" create -y -p "$prefix" --override-channels -c conda-forge -c bioconda \
            mmseqs2=17.b804f || die "MMseqs2 installation failed"
    fi
    "$prefix/bin/mmseqs" version || die "MMseqs2 failed its version check"
}

check_runtime() {
    conda_run voxbind python -c 'import torch, hydra, gemmi, gdown, pyuul, rdkit, voxbind, dataset
from importlib.metadata import version
for name, expected in {"torch":"2.5.1", "hydra-core":"1.3.2", "gemmi":"0.7.5", "pyuul":"0.4.2", "rdkit":"2024.3.6"}.items():
    if version(name).split("+")[0] != expected:
        raise SystemExit(f"{name}: expected {expected}, got {version(name)}")
print("voxbind", torch.__version__, "CUDA available", torch.cuda.is_available())' || die "Training environment check failed"
    conda_run "$VOXEVAL_ENV" python -c 'import vina, meeko, posecheck, posebusters, prolif, rdkit
from importlib.metadata import version
for name, expected in {"vina":"1.2.2", "posecheck":"1.3.1", "posebusters":"0.6.5", "rdkit":"2024.9.6"}.items():
    if version(name) != expected:
        raise SystemExit(f"{name}: expected {expected}, got {version(name)}")
    print(name, expected)' || die "Evaluation environment check failed"
    "$REPO_ROOT/task1-affinity_regression/baselines/_tools/mmseqs/bin/mmseqs" version || die "Run bash script/00_setup_env.sh mmseqs"
}

build_voxbind() {
    _maybe_drop voxbind
    if _env_exists voxbind; then log "env 'voxbind' already present — skipping (--rebuild to rebuild)"; return; fi
    local lock="$REPO_ROOT/env/voxbind.conda-lock.yml"
    _install_from_condalock voxbind "$lock"
    log "installing VoxBind (editable) into 'voxbind'"
    ( cd "$REPO_ROOT" && conda_run voxbind pip install --no-cache-dir -e . ) || die "pip install -e . failed"
    log "voxbind ready"
}

VINA_SDIST_URL="https://files.pythonhosted.org/packages/e8/a1/a78ed0923e8e78532e0eb1183593d1005a71592b36fbcea69e95233f2734/vina-1.2.2.tar.gz"
VINA_SDIST_SHA256="abffdc8cf7d4844ac7d78fcb68ba073c66898518169df9367e14b37a00f43d3d"
build_voxeval() {
    local env="$VOXEVAL_ENV"
    _maybe_drop "$env"
    if _env_exists "$env"; then log "env '$env' already present — skipping (--rebuild to rebuild)"; return; fi
    banner "building '$env' (Vina 1.2.2 + PoseCheck 1.3.1 + PoseBusters 0.6.5, python 3.10)"
    "$CONDA_LAUNCHER" create -y -n "$env" --file "$REPO_ROOT/env/voxeval.conda-linux-64.lock" \
        || die "$env conda layer failed"
    local py; py="$(env_python "$env")" || die "env '$env' not visible after create"
    local prefix; prefix="$(dirname "$(dirname "$py")")"
    "$py" -m pip install --no-cache-dir -r "$REPO_ROOT/env/voxeval.pip.lock.txt" || die "$env pip layer failed"
    local src; src="$(mktemp -d)"
    "$py" - "$VINA_SDIST_URL" "$VINA_SDIST_SHA256" "$src" <<'PY' || die "vina sdist download or checksum failed"
import hashlib, sys, tarfile, urllib.request
url, sha, dest = sys.argv[1:]
path = dest + "/vina.tar.gz"
urllib.request.urlretrieve(url, path)
assert hashlib.sha256(open(path, "rb").read()).hexdigest() == sha, "checksum mismatch"
tarfile.open(path).extractall(dest)
PY
    echo "1.2.2" > "$src/vina-1.2.2/vina/version.py"
    "$py" -m pip install --no-cache-dir "setuptools<66" wheel || die "$env setuptools pin failed"
    CONDA_PREFIX="$prefix" PATH="$prefix/bin:$PATH" \
        "$py" -m pip install --no-cache-dir --no-build-isolation "$src/vina-1.2.2" || die "vina 1.2.2 build failed"
    rm -rf "$src"
    "$py" -m pip install --no-cache-dir \
        "AutoDockTools_py3 @ git+https://github.com/Valdes-Tresanco-MS/AutoDockTools_py3.git@aee55d50d5bdcfdbcd80220499df8cde2a8f4b2a" \
        || die "AutoDockTools_py3 install failed"
    "$py" -m pip install --no-cache-dir --no-deps "posecheck==1.3.1" || die "posecheck install failed"
    "$py" -c "import vina, meeko, posecheck, posebusters, prolif, rdkit, importlib.metadata as m; \
print({n: m.version(n) for n in ('vina', 'rdkit', 'posecheck', 'posebusters', 'meeko')})" \
        || die "$env import check failed"
    log "$env ready"
}

for t in "${TARGETS[@]}"; do
    case "$t" in
        --check)    check_runtime ;;
        mmseqs)     install_mmseqs ;;
        voxbind)    build_voxbind ;;
        voxeval)    build_voxeval ;;
        *) die "unknown target '$t' (use: voxbind | voxeval | mmseqs | --check)" ;;
    esac
done

banner "environment summary"
for e in voxbind voxeval; do
    if _env_exists "$e"; then printf "  %-8s OK  (%s)\n" "$e" "$(env_python "$e")"; else printf "  %-8s MISSING\n" "$e"; fi
done
echo
log "done. Next: python -m dataset.build all"
