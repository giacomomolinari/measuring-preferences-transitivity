import os
from pathlib import Path
from dotenv import load_dotenv

import anthropic
import openai
from anthropic import Anthropic
from openai import OpenAI
from openrouter import OpenRouter, errors

from typing import TypedDict, Any

from anthropic.types import Message
from openai.types.responses import Response

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]
ANTHROPIC_MODELS = [
    "claude-opus-5"
]

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_MODELS = [
    "gpt-5.6"
]

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]

OPENROUTER_MODELS = [
    "anthropic/claude-sonnet-5",
    "anthropic/claude-haiku-4.5",
    "anthropic/claude-3-haiku",
    "google/gemini-3.1-flash-lite",
    "openai/gpt-5-mini",
    "openai/gpt-4.1-nano",
    "openai/gpt-3.5-turbo"
]

OPENROUTER_MODEL_TO_PROVIDER = {
    "anthropic/claude-sonnet-5" : "anthropic",
    "anthropic/claude-haiku-4.5" : "anthropic",
    "anthropic/claude-3-haiku" : "anthropic",
    "google/gemini-3.1-flash-lite" : "google-vertex/global",
    "openai/gpt-5-mini" : "openai",
    "openai/gpt-4.1-nano" : "openai",
    "openai/gpt-3.5-turbo" : "openai"
}

# Since not all openAI/openRouter models support reasoning.effort="none", 
# this lists the minimum supported reasoning effort per model
MODEL_CAPABILITIES = {
    "anthropic/claude-sonnet-5" : {"min_effort": "none"},
    "anthropic/claude-haiku-4.5": {"min_effort": "none"},
    "anthropic/claude-3-haiku" : {"min_effort": "none"},
    "google/gemini-3.1-flash-lite" : {"min_effort": "none"},
    "openai/gpt-5-mini" : {"min_effort": "low"} ,
    "openai/gpt-4.1-nano": {"min_effort": "none"},
    "openai/gpt-3.5-turbo" : {"min_effort": "none"}
}

STOP_REASONS = ["end_turn", "max_tokens", "refusal", "other"]

class MessageResult(TypedDict):
    """
    Unified return type for the model's response to a single message.
    
    Fields:
        model (str) : the model to which the message was sent.
        message (str): the message sent to the model (i.e. the prompt).
        response (str | None): the model's text response to the message. None if there was an error in generating the response.
        stop_reason (str | None): reason why the model stopped before finishing its response. None if model finished its response.
        response_full (Any): full response object returned by the model's API. None if there was an error in generating the response.
        error: (str | None): short description of the error in the model API call. None if there was no error.
        error_detail: (str | None): string representation of the full error object returned by the API, for logging. None if there was no error.
    """
    model: str
    message: str
    response: str | None
    stop_reason: str | None
    response_full: Any 
    error: str | None
    error_detail: str | None

def _build_message_result(
        model: str,
        message: str,
        response: str | None = None,
        stop_reason: str | None = None,
        response_full: Any = None,
        error: str | None = None,
        error_detail: str | None = None,
) -> MessageResult:
    return {
        "model": model,
        "message": message,
        "response": response,
        "stop_reason": stop_reason,
        "response_full": response_full,
        "error": error,
        "error_detail": error_detail
    }

anthropic_client = Anthropic(api_key=ANTHROPIC_API_KEY)
openai_client = OpenAI(api_key=OPENAI_API_KEY)
open_router = OpenRouter(api_key=OPENROUTER_API_KEY,) 


def send_single_message(
        target_api: str, 
        model: str, 
        message: str, 
        max_tokens: int = 1024, 
        thinking: bool = True, 
        effort: str = "medium") -> MessageResult:
    """
    Unified function for sending a single message to a given model API, with no additional context or instructions.

    Parameters:
        target_api (str, required): description of API provider. 
        model (str, required): model name.
        message (str, required): message text. 
        max_tokens (int, optional): maximum tokens output by the model for this request. Defaults to 1024. 
        thinking (bool, optional): set to False to drastically reduce model thinking effort, overriding the "effort" parameter. Defaults to True.
        effort (str, optional): allows to set the level of thinking effort the model should use when processing the request. Defaults to "medium".

    Returns:
        MessageResult: a typed dictionary containing the details of the model's response.
    """
    if target_api not in PROVIDER_DISPATCH:
        raise ValueError(f"target_api must be chosen from: {list(PROVIDER_DISPATCH)}")
    
    return PROVIDER_DISPATCH[target_api](model=model, message=message, max_tokens=max_tokens, thinking=thinking, effort=effort)


def send_single_message_anthropic_api(
        model: str, 
        message: str, 
        max_tokens: int = 1024, 
        thinking: bool = True, 
        effort: str = "medium") -> MessageResult:
    """
    Function for sending a single message via Anthropic API client to a given model, with no additional context or instructions.
    
    Parameters:
        model (str, required): model name.
        message (str, required): message text. 
        max_tokens (int, optional): maximum tokens output by the model for this request. Defaults to 1024. 
        thinking (bool, optional): set to False to drastically reduce model thinking effort, overriding the "effort" parameter. Defaults to True.
        effort (str, optional): allows to set the level of thinking effort the model should use when processing the request. Defaults to "medium".
    Returns:
        MessageResult: a typed dictionary containing the details of the model's response.
    """
    if model not in ANTHROPIC_MODELS:
        raise ValueError(f"Anthropic model must be chosen from: {ANTHROPIC_MODELS}")

    thinking_type = "adaptive" if thinking else "disabled"
    effort_setting = effort if thinking else "low"

    try:
        response = anthropic_client.messages.create(
            model = model,
            max_tokens = max_tokens,
            thinking = {"type":thinking_type},
            output_config = {"effort":effort_setting},
            messages = [{"role":"user", "content":message}],
        )
        return _build_message_result(
                    model = model,
                    message = message,
                    response = "".join(block.text for block in response.content if block.type == "text"),
                    stop_reason = _get_anthropic_stop_reasons(response),
                    response_full = response,
        )
    except anthropic.APIConnectionError as e:
        error_type = "api_connection"
        error = e
    except anthropic.RateLimitError as e:
        error_type = "rate_limit"
        error = e
    except anthropic.APIStatusError as e:
        error_type = f"api_status_code: {e.status_code}"
        error = e
    except anthropic.APIError as e:
        error_type = "other_api_error" 
        error = e
    return _build_message_result(
                model = model,
                message = message,
                stop_reason = "error",
                error = error_type,
                error_detail = str(error)
    )


def _get_anthropic_stop_reasons(response: Message) -> str:
    if response.stop_reason in STOP_REASONS:
        return response.stop_reason
    else:
        return "other"


def send_single_message_openai_api(
        model: str, 
        message: str, 
        max_tokens: int = 1024, 
        thinking: bool = True, 
        effort: str = "medium") -> MessageResult:
    """
    Function for sending a single message via OpenAI API client to a given model, with no additional context or instructions.
        
    Parameters:
        model (str, required): model name.
        message (str, required): message text. 
        max_tokens (int, optional): maximum tokens output by the model for this request. Defaults to 1024. 
        thinking (bool, optional): set to False to drastically reduce model thinking effort, overriding the "effort" parameter. Defaults to True.
        effort (str, optional): allows to set the level of thinking effort the model should use when processing the request. Defaults to "medium".
    Returns:
        MessageResult: a typed dictionary containing the details of the model's response.
    """
    if model not in OPENAI_MODELS:
        raise ValueError(f"OpenAi model must be chosen from: {OPENAI_MODELS}")

    effort_setting = effort if thinking else "none"

    try:
        response = openai_client.responses.create(
                model=model,
                input=message,
                max_output_tokens= max_tokens,
                reasoning= {
                    "effort" : effort_setting
                }
            )

        return _build_message_result(
            model = model,
            message = message,
            response = response.output_text,
            stop_reason = _get_response_stop_reasons(response),
            response_full = response
        )
    except openai.APIConnectionError as e:
        error_type = "api_connection"
        error = e
    except openai.RateLimitError as e:
        error_type = "rate_limit"
        error = e
    except openai.APIError as e:
        error_type = f"api_status_code: {e.code}"
        error = e
    return _build_message_result(
                model = model,
                message = message,
                stop_reason = "error",
                error = error_type,
                error_detail = str(error)
    )


def _get_response_stop_reasons(response: Any) -> str:
    """
    Extracts stop reason from response for both OpenAI and OpenRouter clients.
    """
    reason = getattr(response.incomplete_details, "reason", None)
    if reason is None:
        return "end_turn"
    elif reason == "max_output_tokens":
        return "max_tokens"
    elif reason == "content_filter":
        return "rejected"
    else:
        return "other"

def send_single_message_openrouter_api(
        model: str, 
        message: str, 
        max_tokens: int = 1024, 
        thinking: bool = True, 
        effort: str = "medium") -> MessageResult:
    """
    Function for sending a single message via OpenRouter API client to a given model, with no additional context or instructions.
        
    Parameters:
        model (str, required): model name.
        message (str, required): message text. 
        max_tokens (int, optional): maximum tokens output by the model for this request. Defaults to 1024. 
        thinking (bool, optional): set to False to drastically reduce model thinking effort, overriding the "effort" parameter. Defaults to True.
        effort (str, optional): allows to set the level of thinking effort the model should use when processing the request. Defaults to "medium".
    Returns:
        MessageResult: a typed dictionary containing the details of the model's response.
    """
    if model not in OPENROUTER_MODELS:
        raise ValueError(f"OpenRouter model must be chosen from: {OPENROUTER_MODELS}")
    
    effort_setting = effort if thinking else MODEL_CAPABILITIES[model]["min_effort"]
    try:
            response = open_router.responses.send(
                model=model,
                input=message,
                max_output_tokens=max_tokens,
                reasoning = {
                    "effort": effort_setting
                },
                provider= { "order": OPENROUTER_MODEL_TO_PROVIDER[model], 
                            "allow_fallbacks":False},
            )
            return _build_message_result(
                        model = model,
                        message = message,
                        response = "".join([block.text for output_block in response.output if output_block.type == "message"
                                            for block in output_block.content if block.type == "output_text"]), 
                        stop_reason = _get_response_stop_reasons(response),
                        response_full = response, 
                    )
    except errors.RequestTimeoutResponseError as e:
            error_type = "api_connection"
            error = e
    except errors.TooManyRequestsResponseError as e:
            error_type = "rate_limit"
            error = e
    except errors.OpenRouterError as e:
            error_type = "other_api_error"
            error = e
    return _build_message_result(
                    model = model,
                    message = message,
                    stop_reason = "error",
                    error = error_type,
                    error_detail = str(error)
    )
    
def model_to_default_api(model : str) -> str:
    if model in ANTHROPIC_MODELS:
        return "anthropic"
    elif model in OPENAI_MODELS:
        return "openai"
    elif model in OPENROUTER_MODELS:
        return "openrouter"
    else:
        raise ValueError(f"Model must be chosen from supported list: {ANTHROPIC_MODELS + OPENAI_MODELS + OPENROUTER_MODELS}")

PROVIDER_DISPATCH = {
    "anthropic" : send_single_message_anthropic_api,
    "openai" : send_single_message_openai_api,
    "openrouter": send_single_message_openrouter_api
}