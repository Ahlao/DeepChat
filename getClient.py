import os
from openai import OpenAI
from anthropic import Anthropic
from google import genai
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = {
    "openai":   {"base_url": None,                                   "key": "OPENAI_API_KEY",   "model": "gpt-4o"},
    "deepseek": {"base_url": "https://api.deepseek.com",             "key": "DEEPSEEK_API_KEY", "model": "deepseek/DeepSeek-V4.1-Flash-1017"},
    "groq":     {"base_url": "https://api.groq.com/openai/v1",       "key": "GROQ_API_KEY",     "model": "openai/gpt-oss-120b"},
    "kimi":     {"base_url": "https://api.moonshot.ai/v1",           "key": "MOONSHOT_API_KEY", "model": "kimi-k2-0905-preview"},
    "qwen":     {"base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "key": "DASHSCOPE_API_KEY", "model": "qwen-plus"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1",         "key": "OPENROUTER_API_KEY", "model": "deepseek/deepseek-v4.1-flash-1214"},
    "gemini":   {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                  "key": "GEMINI_API_KEY",    "model": "gemini-2.5-flash"},
    "anthropic": {"base_url": "https://api.anthropic.com/v1/",
                  "key": "ANTHROPIC_API_KEY", "model": "claude-sonnet-5-5"},
}

def get_client(provider: str) -> tuple[OpenAI | Anthropic | genai.Client, str]:
    if provider not in PROVIDERS:
            raise ValueError(
                f"Provider '{provider}' is not supported. "
                f"Supported providers: {', '.join(PROVIDERS.keys())}"
            )
    
    p = PROVIDERS[provider]
    api_key = os.getenv(p["key"])
    
    if not api_key:
            raise ValueError(
                f"API key for provider '{provider}' not found. "
                f"Please set the environment variable '{p['key']}'."
            )

    client = OpenAI(api_key=api_key, base_url=p["base_url"])
    return client, p["model"]

checkclient = """ 
    if provider == "anthropic":
        client = Anthropic(api_key=api_key)
    elif provider == "gemini":
        client = genai.Client(api_key=api_key)
    else:
        client = OpenAI(api_key=api_key, base_url=p["base_url"])
    return client, p["model"]
"""

def get_client1(provider: str) -> tuple[OpenAI, str]:
    
    if provider not in PROVIDERS:
        raise ValueError(
            f"Provider '{provider}' is not supported. "
            f"Supported providers: {', '.join(PROVIDERS.keys())}"
        )

    p = PROVIDERS[provider]
    api_key = os.getenv(p["key"])
    if not api_key:
        raise ValueError(
            f"API key for provider '{provider}' not found. "
            f"Please set the environment variable '{p['key']}'."
        )

    client = OpenAI(api_key=api_key, base_url=p["base_url"])
    return client, p["model"]