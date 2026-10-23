from pydantic import BaseModel, Field
from typing import Any


class FunctionCall(BaseModel):
    prompt: str = Field(min_length=1)


class FunctionDefinition(BaseModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, Any]
    returns: dict[str, Any]


class FunctionCallResult(BaseModel):
    prompt: str = Field(min_length=1)
    name: str = Field(min_length=1)
    parameters: dict[str, Any]
