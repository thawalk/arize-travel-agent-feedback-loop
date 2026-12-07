"""Feedback loop around the unchanged starter agent.

Every feedback_loop entrypoint imports this package before any agent module, so:
- agent/config.py's load_dotenv() reads no ancestor .env (python-dotenv 1.2.2 honours
  PYTHON_DOTENV_DISABLED),
- launcher Anthropic overrides (a proxy base URL, auth tokens, custom headers, profile,
  federation or cloud-provider settings) never reach the client agent/loop.py builds at
  import. Only ANTHROPIC_MODEL, the starter's own setting, survives.
- ANTHROPIC_API_KEY holds a non-secret placeholder until a live entrypoint replaces it
  with the project key, so the SDK never falls through to on-disk profile discovery.
"""

import os

NO_KEY = "feedback-loop-no-key"

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
for _name in [n for n in os.environ if n.startswith("ANTHROPIC_") and n != "ANTHROPIC_MODEL"]:
    del os.environ[_name]
os.environ["ANTHROPIC_API_KEY"] = NO_KEY
