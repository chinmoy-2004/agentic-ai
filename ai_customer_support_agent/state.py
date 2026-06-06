from typing import TypedDict, List


class GraphState(TypedDict):
    query: str
    intent: str
    context: List[str]
    category: str
    financial_info: dict
    priority:str
    message: str
    result:str