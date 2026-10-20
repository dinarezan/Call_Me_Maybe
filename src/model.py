from pydantic import BaseModel
from typing import Any

class FunctionCall(BaseModel):
    prompt: str


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    returns: dict[str, Any]

class FunctionCallResult(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, Any]
