"""Use localgate with LangChain through its OpenAI-compatible chat and embedding APIs.

    pip install langchain-openai
    python examples/langchain_example.py

The gateway URL, key and chat model come from LOCALGATE_URL, LOCALGATE_API_KEY and
LOCALGATE_MODEL, with the same defaults as examples/openai_sdk_example.py. Embeddings use
LOCALGATE_EMBEDDING_MODEL, which defaults to nomic-embed-text.
"""

import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

API_KEY = os.environ.get("LOCALGATE_API_KEY", "lg_your_key_here")
BASE_URL = os.environ.get("LOCALGATE_URL", "http://localhost:8000/v1")
MODEL = os.environ.get("LOCALGATE_MODEL", "llama3")
EMBEDDING_MODEL = os.environ.get("LOCALGATE_EMBEDDING_MODEL", "nomic-embed-text")

llm = ChatOpenAI(base_url=BASE_URL, api_key=API_KEY, model=MODEL)
embeddings = OpenAIEmbeddings(base_url=BASE_URL, api_key=API_KEY, model=EMBEDDING_MODEL)


def basic_chat() -> None:
    reply = llm.invoke("In one sentence: what is an API gateway?")
    print("Reply:", reply.content)


def streaming() -> None:
    for chunk in llm.stream("Count from 1 to 5."):
        if chunk.content:
            print(chunk.content, end="", flush=True)
    print()


def embedding() -> None:
    vector = embeddings.embed_query("An API gateway routes requests to inference backends.")
    print("Dimensions:", len(vector))
    print("First values:", [round(value, 4) for value in vector[:3]])


if __name__ == "__main__":
    print("--- basic chat")
    basic_chat()
    print("\n--- streaming")
    streaming()
    print("\n--- embeddings")
    embedding()
