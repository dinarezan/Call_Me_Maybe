from llm_sdk import Small_LLM_Model
import json
from typing import Any
from pydantic import BaseModel, ConfigDict, ValidationError
from .model import FunctionDefinition, FunctionCall, FunctionCallResult
from argparse import Namespace
from .decoder import Decoder


class SolveError(Exception):
    """Raised when one request cannot be turned into a function call."""


def build_header(defs: list[FunctionDefinition]) -> str:
    functions = "Available functions:\n["
    for d in defs:
        params: dict[str, Any] = d.parameters
        p_str = ", ".join(f"{key}: <type: {type.get('type')}>"
                          for key, type in params.items())
        d_str = (f"\nFunction: {d.name}\n"
                 f"Description: {d.description}\n"
                 f"Parameters:({p_str})\n")
        functions += d_str
    functions += ("]\n\nCopy values exactly from the request. "
                  "For regex parameters use simple patterns, "
                  "e.g. [0-9]+ for numbers, [aeiouAEIOU] for vowels. "
                  "Copy source string exactly from the request\n"
                  "If the request doesn't have similarities with any of the "
                  "previously listed function names, name the function "
                  "fn_unknown. Here are some examples:\n\n"
                  "Request: What is the subtraction of -0.9 and 3.7?\n"
                  "Function: fn_add_numbers\n"
                  "a: -0.9\n"
                  "b: 3.7\n\n"
                  "Request: Replace all the vowels in 'Cat with a hat rides "
                  "a bat' with asterisks.\n"
                  "Function: fn_substitute_string_with_regex\n"
                  "source_string: Cat with a hat rides a bat\n"
                  "regex: [aeiouAEIOU]\n"
                  "replacement: *\n\n"
                  "Request: Reverse name Dina\n"
                  "Function: fn_reverse_string\n"
                  "s: Dina\n\n"
                  "Request: My aunt grows apples and is 67 years old.\n"
                  "Function: fn_unknown\n")
    return functions


class LLM(BaseModel):
    """Turns natural-language requests into validated function calls."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    llm: Small_LLM_Model
    args: Namespace
    decoder: Decoder

    def solve(self, header: str, request: FunctionCall,
              defs: list[FunctionDefinition]) -> FunctionCallResult:
        prompt = header + f"Request: {request.prompt}\nFunction: "
        ids = self.llm.encode(prompt).tolist()[0]
        try:
            options = [d.name for d in defs] + ["fn_unknown"]
            name = self.decoder.choose(ids, options)
            if name == "fn_unknown":
                raise SolveError("Request doesn't match any function name")
        except ValueError as e:
            raise SolveError(f"could not choose a function :{e}") from e
        prompt += f"{name}\n"
        fdef = next(d for d in defs if d.name == name)
        params: dict[str, Any] = {}
        for pname, spec in fdef.parameters.items():
            prompt += f"{pname}:"
            ids = self.llm.encode(prompt).tolist()[0]
            try:
                value = self.decoder.get_value(ids, spec.get("type", ""))
                params[pname] = (value.strip() if isinstance(value, str)
                                 else value)
                shown = (str(value).lower() if isinstance(value, bool)
                         else value)
                prompt += f"{shown}\n"
            except (ValueError, TypeError) as e:
                raise SolveError(f"Parameter {pname}: {e}") from e
        try:
            return FunctionCallResult(prompt=request.prompt,
                                      name=name, parameters=params)
        except ValidationError as e:
            raise SolveError(f"Invalid result: {e}") from e

    def json_output(self) -> None:
        results = []
        with open(self.args.functions_definition, 'r') as f:
            defs = [FunctionDefinition(**d) for d in json.load(f)]
        with open(self.args.input, 'r') as f:
            requests = [FunctionCall(**r) for r in json.load(f)]
        header = build_header(defs)
        for r in requests:
            try:
                result = self.solve(header, r, defs)
                results.append(result.model_dump())
                print(f"Request resolved: {result.prompt}\n"
                      f"Name: {result.name}\n"
                      f"Parameters: {result.parameters}\n")
            except SolveError as e:
                print(f"Skipping '{r.prompt}': {e}\n")
        try:
            with open(self.args.output, 'w') as f:
                json.dump(results, f, indent=2)
        except OSError:
            print(f"Failed to write into {self.args.output}")
