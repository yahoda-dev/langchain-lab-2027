from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.documents import Document
import httpx

from langchain_lab_2027.common import DEFAULT_MODEL


def main() -> None:
    say_hello()


def get_installed_models(base_url: str = "http://localhost:11434"):
    response = httpx.get(f"{base_url}/api/tags", timeout=10.0)
    response.raise_for_status()
    data = response.json()
    models = [model["name"] for model in data.get("models", [])]
    for name in models:
        print(name)


def say_hello(model: str = DEFAULT_MODEL) -> str:
    llm = ChatOllama(model=model)
    # response = llm.invoke("안녕")
    # print(response.content)
    for chunk in llm.stream("안녕"):
        print(chunk.content, end="", flush=True)


if __name__ == "__main__":
    main()
