"""Model construction, in one place.

Every chat model in the app comes from here, so switching providers is a single
edit rather than a hunt through five files.
"""

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import CHAT_MODEL


def chat_model(model: str = CHAT_MODEL, **kwargs) -> ChatGoogleGenerativeAI:
    """A Gemini chat model. Reads GOOGLE_API_KEY from the environment."""
    return ChatGoogleGenerativeAI(model=model, **kwargs)


def message_text(message) -> str:
    """The plain text of a model response or stream chunk.

    Gemini hands back `content` as a list of typed blocks — visible text plus
    thinking signatures and other metadata — rather than a string. Anything
    that concatenates or calls .strip() on raw content will break on that, so
    every response in this codebase goes through here first.
    """
    # Order matters: langchain-core's .text is a str subclass that is *also*
    # callable, for back-compat with the old .text() method. Testing callable()
    # first would invoke it and trip a deprecation warning on every response.
    # str() because .text hands back a TextAccessor (a str subclass); plain str
    # is what gets checkpointed and JSON-serialized downstream.
    text = getattr(message, "text", None)
    if isinstance(text, str):
        return str(text)
    if callable(text):
        return str(text())

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return str(content)
