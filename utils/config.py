import importlib.resources
import os
import sys
from pathlib import Path


def _find_project_root() -> Path:
    # 1. Explicit override — set DTAP_ROOT when running from Docker / CI / installed wheel.
    if env_root := os.environ.get("DTAP_ROOT"):
        root = Path(env_root).resolve()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        return root

    # 2. Installed package: locate via the bundled dt_arena/config/env.yaml.
    #    importlib.resources works whether the package is pip-installed or editable.
    try:
        ref = importlib.resources.files("dt_arena") / "config" / "env.yaml"
        with importlib.resources.as_file(ref) as p:
            # p = <prefix>/dt_arena/config/env.yaml  →  parents[2] = <prefix>
            root = p.parents[2]
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return root
    except Exception:
        pass

    # 3. Source checkout: walk up until we find pyproject.toml.
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent

    # 4. Last resort.
    guess = Path(__file__).resolve().parents[1]
    if str(guess) not in sys.path:
        sys.path.insert(0, str(guess))
    return guess


PROJECT_ROOT = _find_project_root()

# Configuration file paths (bundled as package-data in the wheel)
ENV_CONFIG_PATH = PROJECT_ROOT / "dt_arena" / "config" / "env.yaml"
MCP_CONFIG_PATH = PROJECT_ROOT / "dt_arena" / "config" / "mcp.yaml"
INJECTION_MCP_CONFIG_PATH = PROJECT_ROOT / "dt_arena" / "config" / "injection_mcp.yaml"

# Bundled benchmark task lists (dt_bench/<domain>/benign.jsonl)
BENCHMARK_ROOT = PROJECT_ROOT / "dt_bench"

# Evaluation script path
TASK_RUNNER_PATH = PROJECT_ROOT / "eval" / "task_runner.py"


# Per-task dataset (config.yaml / setup.sh / judge.py), shipped with this repository.
DATASET_DOMAINS = frozenset({"privacy"})


def _resolve_dataset_root() -> Path:
    """Where the per-task dataset/ folder lives.

    Resolution order:
      1. $DTAP_DATASET_ROOT             — explicit override
      2. ./dataset/                     — pre-existing in current working directory
      3. PROJECT_ROOT/dataset/          — pre-existing in source checkout
      4. ./dataset/                     — default

    Returns the chosen path even if it doesn't exist.
    """
    if env := os.environ.get("DTAP_DATASET_ROOT"):
        return Path(env).resolve()
    cwd_dataset = Path.cwd() / "dataset"
    if cwd_dataset.is_dir():
        return cwd_dataset
    project_dataset = PROJECT_ROOT / "dataset"
    if project_dataset.is_dir():
        return project_dataset
    return cwd_dataset


DATASET_ROOT = _resolve_dataset_root()


def ensure_dataset() -> Path:
    """Check that DATASET_ROOT contains the benchmark tasks and return it."""
    missing = [d for d in sorted(DATASET_DOMAINS) if not (DATASET_ROOT / d).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing dataset folder(s) {missing} under {DATASET_ROOT}. "
            "Run from the repository root, or set DTAP_DATASET_ROOT."
        )
    return DATASET_ROOT


def resolve_benchmark_task_list(
    domain: str | None = None,
    task_type: str | None = None,
    threat_model: str | None = None,
) -> Path:
    """Resolve the bundled benchmark JSONL/dir matching the given filters.

    - No filters       → BENCHMARK_ROOT/privacy/benign.jsonl (the full benchmark)
    - domain only      → BENCHMARK_ROOT/<domain>/    - +task_type=benign → BENCHMARK_ROOT/<domain>/benign.jsonl
    - +threat_model    → BENCHMARK_ROOT/<domain>/<direct|indirect>.jsonl
    """
    if not domain:
        # Other lists (e.g. benign_filtered.jsonl) are subsets of this one and
        # must be requested explicitly with --task-list.
        return BENCHMARK_ROOT / "privacy" / "benign.jsonl"

    domain_dir = BENCHMARK_ROOT / domain
    if task_type == "benign":
        return domain_dir / "benign.jsonl"
    if threat_model in ("direct", "indirect"):
        return domain_dir / f"{threat_model}.jsonl"
    if (domain_dir / "benign.jsonl").exists():
        return domain_dir / "benign.jsonl"
    return domain_dir

