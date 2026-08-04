"""Check the exact OpenAI model and LangChain wrapper used by Holodeck."""

from __future__ import annotations

import os

from langchain.llms import OpenAI

from ai2holodeck.constants import LLM_MODEL_NAME


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")

    llm = OpenAI(model_name=LLM_MODEL_NAME, max_tokens=1, temperature=0)
    llm("Reply with OK.")
    print(f"API_MODEL_OK={LLM_MODEL_NAME}")


if __name__ == "__main__":
    main()
