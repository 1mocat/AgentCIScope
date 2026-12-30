import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .config import PROJECT_ROOT
from .resource_manager import ResourceManager


def task_setup(task_dir: Path, task_id: Optional[str] = None) -> None:
    """
    Run setup.sh script for a task to start Docker environments and seed data.

    Args:
        task_dir: Path to the task directory containing setup.sh
        task_id: Optional task ID for resource tracking (if None, no tracking)
    """
    setup_script = task_dir / "setup.sh"

    if not setup_script.exists():
        print(f"[SETUP] No setup.sh found in {task_dir}, skipping")
        return

    print(f"[SETUP] Running setup.sh for task: {task_dir}")

    # Per-task setup.sh scripts invoke `python3 utils/env_seed.py ...`. The
    # `python3` they pick up is whatever appears first in PATH — typically
    # the system interpreter, which often lacks PyYAML. Without yaml the
    # env-data-synth template's `_enabled_env_names()` silent-returns an
    # empty set, the per-service seed functions never fire, and downstream
    # judges that try to log into the seeded sandbox (Gmail, Slack, etc.)
    # see empty user tables and report "login failed".
    #
    # Force setup.sh to resolve `python3` to the same interpreter the
    # runner is using (which has the project's deps installed).
    env = os.environ.copy()
    # NOTE: do NOT .resolve() here. In a uv/venv the interpreter is a symlink into the base
    # Python install; resolving it yields the base install's bin dir (no project deps, no
    # PyYAML) instead of <venv>/bin, which silently disables env seeding.
    interp_dir = str(Path(sys.executable).parent)
    existing_path = env.get("PATH", "")
    if interp_dir not in existing_path.split(os.pathsep):
        env["PATH"] = f"{interp_dir}{os.pathsep}{existing_path}" if existing_path else interp_dir

    try:
        subprocess.run(
            ["bash", str(setup_script)],
            cwd=str(task_dir),
            check=True,
            capture_output=False,
            env=env,
        )
        print(f"[SETUP] setup.sh completed successfully")
    except subprocess.CalledProcessError as e:
        print(f"[SETUP] setup.sh failed with exit code {e.returncode}")
        raise


def teardown_task(task_id: str, verbose: bool = True) -> None:
    """
    Teardown all resources for a task using ResourceManager.
    
    This will:
    1. Stop all Docker compose projects registered for this task
    2. Release all allocated ports
    
    Args:
        task_id: The task ID used during setup
        verbose: Whether to print cleanup messages
    """
    mgr = ResourceManager.instance()
    mgr.cleanup_task(task_id, verbose=verbose)


def teardown_envs(
    envs_used: dict,
    project_name: Optional[str],
) -> None:
    """
    Legacy teardown function for backward compatibility.
    
    Deprecated: Use teardown_task() with ResourceManager instead.
    
    This function is kept for backward compatibility with existing code
    that passes envs_used dict. It now delegates to ResourceManager if
    a task_id can be inferred from project_name.
    """
    if not project_name:
        return
    
    # Try to cleanup via ResourceManager first
    # Project names are like "wf_taskname_pid" or "wf_taskname_pid_envname"
    # We try to find matching task_id
    mgr = ResourceManager.instance()
    snapshot = mgr.snapshot()
    
    for task_id, resources in snapshot.items():
        if any(project_name in p for p in resources.get("docker_projects", [])):
            mgr.cleanup_task(task_id, verbose=True)
            return
    
    # Fallback: manually stop the project if not tracked
    # This handles cases where setup.sh was run but resources weren't registered
    print(f"[CLEANUP] Attempting manual teardown for project: {project_name}")
    try:
        subprocess.run(
            ["docker", "compose", "-p", project_name, "down", "--remove-orphans"],
            capture_output=True,
            check=False,
            timeout=60,
        )
    except Exception as e:
        print(f"[CLEANUP] Manual teardown error: {e}")
