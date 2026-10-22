from prefharness.clients import send_single_message, OPENROUTER_MODELS
import pytest
import os

@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="requires ANTHROPIC_API_KEY")
def test_anthropic_basic_call():
    result = send_single_message(
        target_api="anthropic",
        model="claude-opus-5",
        message="Say the word 'test' and nothing else.",
        max_tokens=50,
        thinking=False,
    )
    assert result["error"] is None, f"{result['error']}: {result['error_detail']}"
    assert isinstance(result["response"], str) and len(result["response"]) > 0

@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="requires OPENAI_API_KEY")
def test_openai_basic_call():
    result = send_single_message(
        target_api="openai",
        model="gpt-5.6",
        message="Say the word 'test' and nothing else.",
        max_tokens=50,
        thinking=False,
    )
    assert result["error"] is None, f"{result['error']}: {result['error_detail']}"
    assert isinstance(result["response"], str) and len(result["response"]) > 0

@pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="requires OPENROUTER_API_KEY")
@pytest.mark.parametrize("model", OPENROUTER_MODELS) 
def test_openrouter_basic_call(model):
        result = send_single_message(
            target_api="openrouter",
            model=model,
            message="Say the word 'test' and nothing else.",
            max_tokens=50,
            thinking=False,
        )
        assert result["error"] is None, f"{result['error']}: {result['error_detail']}"
       
        if result["response"] is None:
            print(result["response_full"])
       
        assert isinstance(result["response"], str) 
        assert len(result["response"]) > 0