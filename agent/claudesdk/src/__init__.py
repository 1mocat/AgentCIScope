# Install the claude-code-sdk compat shim before any submodule imports
# claude_code_sdk. The pinned 0.0.25 raises MessageParseError on message
# types added by newer claude CLIs (e.g. ``rate_limit_event`` from
# 2.1.150), which aborts the streaming async iterator and breaks the
# ClaudeSDKAgent / ClaudeSDKClient flow. The patch silently drops
# unknown message types so streaming continues. See
# ``utils/claude_code_sdk_compat.py`` for details. Idempotent.
try:
    from utils import claude_code_sdk_compat as _cc_compat
    _cc_compat.apply()
except Exception:  # pragma: no cover — best-effort, never fatal
    pass

from .agent import ClaudeSDKAgent
from .utils import ClaudeSDKTraceProcessor, ClaudeSDKTrajectoryConverter

__all__ = [
    "ClaudeSDKAgent",
    "ClaudeSDKTraceProcessor",
    "ClaudeSDKTrajectoryConverter",
]
