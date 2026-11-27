"""
CHERIE: Autonomous Software Engineering Agent
Powered by NVIDIA Build Models with Project-Local Private Memory & Safety Checkpoints.
"""

__all__ = ["VERSION", "main"]


def __getattr__(name: str):
    if name == "VERSION":
        from .config import VERSION
        return VERSION
    if name == "main":
        from .agent_loop import main
        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
