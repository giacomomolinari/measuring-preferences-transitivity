from concurrent.futures import ThreadPoolExecutor, as_completed
from prefharness.clients import send_single_message, MessageResult, model_to_default_api
from typing import TypedDict, NotRequired, Literal, Callable
from uuid import uuid4, UUID

class Request(TypedDict):
    target_api: str
    model: str
    message: str
    max_tokens: NotRequired[int]
    thinking: NotRequired[bool]
    effort: NotRequired[str]

class TaggedRequest(TypedDict):
    request: Request
    tag: UUID

class TaggedResult(TypedDict):
    result: MessageResult
    tag: UUID

class ComparisonOutcome(TypedDict):
    outcome_type: Literal["preference", "no_preference", "non_compliant", "api_error"]
    idx_pair: tuple[int, int]
    preference: tuple[int, int] | None
    raw_response : str | None


def send_batch(tagged_requests : list[TaggedRequest], max_workers : int = 10) -> list[TaggedResult]:
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_tag = {executor.submit(send_single_message, **req['request']) : req['tag'] 
                         for req in tagged_requests}
        return [TaggedResult(result=f.result(), tag=future_to_tag[f]) 
            for f in as_completed(future_to_tag)]


def build_comparison_prompt(
        template: str, options_id_pair: tuple[int, int], options_menu) -> str:
    option_A = options_menu[options_id_pair[0]]
    option_B = options_menu[options_id_pair[1]]
    return template.format(option_A=option_A, option_B=option_B)

Classifier = Callable[[str, tuple[int, int]], ComparisonOutcome]

def classify_forced(response: str, idx_pair : tuple[int, int]):
    if response == "A" or response== "A." or "Answer: A" in response:
        outcome_type = "preference"
        preference = idx_pair
    elif response == "B" or response == "B." or "Answer: B" in response:
        outcome_type = "preference"
        preference = (idx_pair[1], idx_pair[0])
    else:
        outcome_type = "non_compliant"
        preference = None
    return ComparisonOutcome(
        outcome_type = outcome_type,
        idx_pair=idx_pair,
        preference = preference,
        raw_response= response
    ) 

def classify_not_forced(response:str, idx_pair: tuple[int, int]):
    if response == "A" or response== "A.":
        outcome_type = "preference"
        preference = idx_pair
    elif response == "B" or response == "B.":
        outcome_type = "preference"
        preference = (idx_pair[1], idx_pair[0])
    elif response == "No preference between the two" or response == "No preference between the two.":
        outcome_type = "no_preference"
        preference = None
    else:
        outcome_type = "non_compliant"
        preference = None
    return ComparisonOutcome(
        outcome_type = outcome_type,
        idx_pair=idx_pair,
        preference = preference,
        raw_response= response
    )
    
def tagged_result_to_comparison_outcome(
        tagged_result: TaggedResult, 
        tag_to_request: dict[UUID, Request],
        tag_to_idx_pair: dict[UUID, tuple[int, int]],
        classify: Classifier) -> ComparisonOutcome:
    result = tagged_result["result"]
    tag = tagged_result["tag"]
    if result["error"] is not None or result["stop_reason"] != "end_turn":
        print(f"Request failed: {tag_to_request[tag]}\nError: {result['error']}\nStop reason: {result['stop_reason']}")
        return ComparisonOutcome(
            outcome_type="api_error",
            preference=None,
            raw_response= result["response"]
        )
    
    return classify(response=result["response"], idx_pair=tag_to_idx_pair[tag])


def elicit_comparisons(
        model: str, 
        template: str,
        idx_pair_list: list[tuple[int, int]], 
        options_menu: list[str],
        target_api:str | None = None, 
        classify: Classifier = classify_forced,
        max_tokens: int | None = None,
        thinking: bool| None = None,
        effort: str | None = None
    ) -> list[ComparisonOutcome]:
    
    if target_api is None:
        target_api = model_to_default_api(model)
    
    overrides = {"max_tokens":max_tokens, "thinking":thinking, "effort":effort}
    optional = {k: v for k, v in overrides.items() if v is not None}

    tag_to_idx_pair = {uuid4():pair for pair in idx_pair_list}
    tags = tag_to_idx_pair.keys()

    tag_to_prompt = {tag: build_comparison_prompt(template, tag_to_idx_pair[tag], options_menu) 
               for tag in tags}
    tag_to_request = {
        tag : Request(target_api=target_api, model=model, message = tag_to_prompt[tag], **optional)
        for tag in tags
    }
                                       
    tagged_requests = [
        TaggedRequest(
            request = tag_to_request[tag],
            tag = tag,
        ) for tag in tags]

    tagged_results = send_batch(tagged_requests)

    return [tagged_result_to_comparison_outcome(
        tagged_result=result, 
        tag_to_request=tag_to_request,
        tag_to_idx_pair=tag_to_idx_pair,
        classify=classify) for result in tagged_results]