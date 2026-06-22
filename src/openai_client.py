import os
from openai import OpenAI
from config import OPENAI_API_KEY

_client = None

def get_openai_client() -> OpenAI | None:
    """Get or initialize the shared OpenAI client."""
    global _client
    if _client is not None:
        return _client
    
    if not OPENAI_API_KEY:
        # Check environment variable directly if config key is empty
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            return None
    else:
        api_key = OPENAI_API_KEY
        
    try:
        _client = OpenAI(api_key=api_key)
        return _client
    except Exception as e:
        print(f"  ⚠️  Failed to initialize OpenAI client: {e}")
        return None

def get_chat_completion(
    messages: list[dict],
    model: str = "gpt-4o-mini",
    max_tokens: int | None = None,
    response_format: dict | None = None,
    temperature: float = 0.0
) -> str | None:
    """Helper to get a chat completion response from OpenAI. Returns None if it fails."""
    client = get_openai_client()
    if not client:
        return None
    
    try:
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format
            
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  ⚠️  OpenAI chat completion failed: {e}")
        return None
