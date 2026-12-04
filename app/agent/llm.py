"""Language-model adapters. The agent talks to anything with `complete(system, messages, tools) -> {'stop_reason', 'content': [blocks]}`.

AnthropicClient wraps the official SDK (an optional dependency: `pip install anthropic`, set ANTHROPIC_API_KEY). It has NOT been run against
the live API in development (no key was available); the agent loop around it is tested with scripted fake clients, including adversarial ones.
"""
import os

DEFAULT_MODEL = "claude-sonnet-5-5"


class AnthropicClient:
    def __init__(self, api_key=None, model=None, client=None, max_tokens=1024):
        self.model = model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens
        if client is not None:
            self.client = client
        else:
            import anthropic                                       # optional dependency, imported only when this engine is chosen
            self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])

    def complete(self, system, messages, tools):
        r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages, tools=tools)
        blocks = []
        for b in r.content:
            t = getattr(b, "type", None)
            if t == "text":
                blocks.append({"type": "text", "text": b.text})
            elif t == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input or {})})
        return {"stop_reason": r.stop_reason, "content": blocks}


def from_environment():
    """The configured engine, or None (offline planner). Never raises: a missing key or SDK means offline."""
    if os.environ.get("AGENT_ENGINE", "").lower() == "offline" or not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        return AnthropicClient()
    except Exception:                                              # SDK not installed or bad configuration
        return None
