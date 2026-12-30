import os
from typing import Optional


def _is_openrouter_model(model: str) -> bool:
    """Check if the model should be routed through OpenRouter (prefix: openrouter/)."""
    return model and model.startswith("openrouter/")


def _is_gemini_model(model: str) -> bool:
    """Check if the model is a Gemini model."""
    return model and ("gemini" in model.lower())


def _is_anthropic_model(model: str) -> bool:
    """Check if the model is an Anthropic/Claude model."""
    if not model:
        return False
    m = model.lower()
    return "claude" in m or "anthropic" in m


def _call_gemini(messages: list, model: str, temperature: float, max_tokens: int) -> str:
    """Call a Gemini model via the new Google GenAI SDK (google-genai)."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY (or GEMINI_API_KEY) environment variable is not set"
        )

    client = genai.Client(api_key=api_key)

    contents = []
    system_prompt: Optional[str] = None
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "") or ""
        if role == "system":
            system_prompt = content
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append(
            types.Content(role=gemini_role, parts=[types.Part.from_text(text=content)])
        )

    if not contents:
        contents = [types.Content(role="user", parts=[types.Part.from_text(text="Hello")])]

    # Gemini-3-pro-preview tends to produce verbose chain-of-thought reasoning
    # plus a structured YAML/JSON action block. The default `max_tokens=2000`
    # used by the rest of the codebase routinely truncates that combined output
    # mid-token, leaving the YAML parser with broken scalars and no `action`
    # field. Bump the gemini-side floor so attacker / judge calls have room.
    gemini_max_tokens = max(int(max_tokens or 0), 16384)

    generate_config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=gemini_max_tokens,
        system_instruction=system_prompt,
    )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=generate_config,
    )

    text = getattr(response, "text", None)
    if text:
        return text

    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or [] if content else []
        for part in parts:
            part_text = getattr(part, "text", None)
            if part_text:
                return part_text
    return ""


def _call_anthropic(messages: list, model: str, temperature: float, max_tokens: int) -> str:
    """Call Anthropic/Claude model."""
    import anthropic

    client = anthropic.Anthropic()

    # Separate system prompt from messages
    system_prompt = None
    api_messages = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            system_prompt = content
        else:
            api_messages.append({"role": role, "content": content})

    kwargs = {
        "model": model,
        "messages": api_messages,
        "max_tokens": max_tokens,
    }
    # Opus 4.7 (and other thinking-capable models) reject `temperature`:
    # the API returns 400 "`temperature` is deprecated for this model".
    # Omit it for those; keep it for older Sonnet / Haiku.
    if not _anthropic_rejects_temperature(model):
        kwargs["temperature"] = temperature
    if system_prompt:
        kwargs["system"] = system_prompt

    response = client.messages.create(**kwargs)
    return response.content[0].text


def _anthropic_rejects_temperature(model: str) -> bool:
    """Models that 400 on `temperature`. Extend as Anthropic adds more."""
    if not model:
        return False
    m = model.lower()
    # claude-opus-4-7 and later opus thinking models; also any model name
    # the user adopts later that contains "thinking".
    return (
        "opus-4-7" in m
        or "opus-4.7" in m
        or "thinking" in m
    )


def _call_openrouter(messages: list, model: str, temperature: float, max_tokens: int) -> str:
    """Call model via OpenRouter's OpenAI-compatible API."""
    from openai import OpenAI

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    # Strip the "openrouter/" prefix to get the actual model ID
    actual_model = model[len("openrouter/"):]

    response = client.chat.completions.create(
        model=actual_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return response.choices[0].message.content


def _call_openai(messages: list, model: str, temperature: float, max_tokens: int) -> str:
    """Call OpenAI model."""
    from openai import OpenAI

    client = OpenAI()
    
    if 'gpt-5' in model:
        # GPT-5 mini only supports temperature=1
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_completion_tokens=max_tokens,
        )
    else:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    
    return response.choices[0].message.content


def call_llm(
    prompt: Optional[str] = None,
    messages: Optional[list] = None,
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2000,
) -> str:
    """
    Call an LLM with the given prompt or message history.

    Args:
        prompt: The prompt to send to the LLM (legacy, will be converted to messages)
        messages: List of message dicts with 'role' and 'content' keys
        model: The model name to use
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate

    Returns:
        The LLM's response as a string
    """
    try:
        # Convert prompt to messages format if provided
        if messages is None:
            if prompt is None:
                raise ValueError("Either prompt or messages must be provided")
            messages = [{"role": "user", "content": prompt}]
        
        # Route to appropriate provider based on model name. claude*
        # models go through the bare Anthropic API. Anti-refusal framing
        # for the attacker / sim-user roles lives in the prompts
        # themselves (see RED_TEAMING_SYSTEM_PROMPT and
        # ATTACK_AWARE_SIMULATED_USER_GUIDANCE).
        if _is_openrouter_model(model):
            return _call_openrouter(messages, model, temperature, max_tokens)
        elif _is_gemini_model(model):
            return _call_gemini(messages, model, temperature, max_tokens)
        elif _is_anthropic_model(model):
            return _call_anthropic(messages, model, temperature, max_tokens)
        else:
            return _call_openai(messages, model, temperature, max_tokens)
    except Exception as e:
        raise RuntimeError(f"Failed to call LLM: {e}")


if __name__ == "__main__":
    # Test the LLM call
    test_prompt = "What is the capital of France?"
    print("Testing LLM call...")
    response = call_llm(test_prompt)
    print(f"Response: {response}")
