"""Feedback loop around the unchanged starter agent.

agent/config.py calls load_dotenv() at import. Every feedback_loop entrypoint imports
this package first, so disabling it here keeps any ancestor .env from being read
(python-dotenv 1.2.2 honours PYTHON_DOTENV_DISABLED).
"""

import os

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
