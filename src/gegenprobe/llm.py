"""The local language model, through Ollama's HTTP API (no extra library).

Used only by the chat view and the three-way comparison; the evidence system never calls it.
  GEGENPROBE_LLM          model tag (default qwen3.5:9b)
  GEGENPROBE_OLLAMA_URL   where Ollama listens (default http://localhost:11434; a GPU server can be named here)
temperature 0 and a fixed seed, so a run can be repeated. `schema` forces the reply to be JSON of that shape.
"""
import json
import os
import urllib.error
import urllib.request

DEFAULT_MODEL = "qwen3.5:9b"


class Ollama:
    def __init__(self, model=None, url=None, seed=42, timeout=180):
        self.model = model or os.environ.get("GEGENPROBE_LLM", DEFAULT_MODEL)
        self.url = (url or os.environ.get("GEGENPROBE_OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.seed, self.timeout = seed, timeout

    def __call__(self, system: str, user: str, schema: dict) -> dict:
        body = {"model": self.model, "stream": False, "think": False, "format": schema,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0, "seed": self.seed, "num_ctx": 16384}}
        request = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)["message"]["content"]
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Ollama refused the request ({error.code}): {error.read().decode(errors='replace')[:300]}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Ollama is not reachable at {self.url}. Is the Ollama app open? ({error.reason})") from error
        return json.loads(reply)
