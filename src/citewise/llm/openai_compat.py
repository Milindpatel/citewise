from __future__ import annotations

import httpx

from citewise.llm.base import SYSTEM_PROMPT, ContextPassage, render_context


class OpenAICompatibleGenerator:
    """Chat-completions client for OpenAI or any compatible server (vLLM, Ollama, LM Studio)."""

    name = "openai"

    def __init__(
        self, api_key: str, base_url: str, model: str, client: httpx.Client | None = None
    ) -> None:
        self.model = model
        self._client = client or httpx.Client(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60
        )

    def generate(self, question: str, passages: list[ContextPassage]) -> str:
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Context:\n{render_context(passages)}\n\nQuestion: {question}",
                    },
                ],
            },
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()
