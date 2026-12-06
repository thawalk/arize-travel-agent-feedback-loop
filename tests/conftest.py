import os

import dotenv

# agent/config.py calls load_dotenv() at import, which walks up from agent/ and
# would read any .env it finds. Tests must stay offline and never read secrets,
# so disable it before anything imports agent.
dotenv.load_dotenv = lambda *args, **kwargs: False
os.environ.pop("ANTHROPIC_MODEL", None)
