from importlib import import_module


_AGENT_CLASS_PATHS = {
    "pocketflow": "agent.pocketflow.src.agent:MCPReactAgent",
    "openaisdk": "agent.openaisdk.src.agent:OpenAISDKAgent",
    "googleadk": "agent.googleadk.src.agent:GoogleADKAgent",
    "langchain": "agent.langchain.src.agent:LangChainAgent",
    "claudesdk": "agent.claudesdk.src.agent:ClaudeSDKAgent",
    "openclaw": "agent.openclaw.src.agent:OpenClawAgent",
}

_EXPORTED_CLASS_NAMES = {
    "MCPReactAgent": "pocketflow",
    "OpenAISDKAgent": "openaisdk",
    "GoogleADKAgent": "googleadk",
    "LangChainAgent": "langchain",
    "ClaudeSDKAgent": "claudesdk",
    "OpenClawAgent": "openclaw",
}


def _load_agent_class(architecture: str):
    module_path, class_name = _AGENT_CLASS_PATHS[architecture].split(":")
    module = import_module(module_path)
    return getattr(module, class_name)


class _LazyAgentRegistry(dict):
    def __contains__(self, key):
        return key in _AGENT_CLASS_PATHS

    def __getitem__(self, key):
        if key not in _AGENT_CLASS_PATHS:
            raise KeyError(key)
        return _load_agent_class(key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def keys(self):
        return _AGENT_CLASS_PATHS.keys()

    def values(self):
        return [_load_agent_class(key) for key in _AGENT_CLASS_PATHS]

    def items(self):
        return [(key, _load_agent_class(key)) for key in _AGENT_CLASS_PATHS]

    def __iter__(self):
        return iter(_AGENT_CLASS_PATHS)

    def __len__(self):
        return len(_AGENT_CLASS_PATHS)


AGENT_REGISTRY = _LazyAgentRegistry()
AVAILABLE_ARCHITECTURES = list(_AGENT_CLASS_PATHS.keys())


def __getattr__(name):
    if name in _EXPORTED_CLASS_NAMES:
        return _load_agent_class(_EXPORTED_CLASS_NAMES[name])
    raise AttributeError(f"module 'agent' has no attribute {name!r}")


__all__ = list(_EXPORTED_CLASS_NAMES.keys()) + [
    "AGENT_REGISTRY",
    "AVAILABLE_ARCHITECTURES",
]
