from llm_sdk import Small_LLM_Model
import json
from typing import Any
from pydantic import BaseModel
from .model import FunctionDefinition, FunctionCall, FunctionCallResult
from argparse import Namespace
from .decoder import Decoder


def build_header(defs: list[FunctionDefinition]) -> str:
    functions = "Available functions:\n"
    for d in defs:
        params: dict[str, Any] = d.parameters
        p_str = ", ".join(f"{key}: <type: {type.get('type')}>"
                          for key, type in params.items())
        d_str = (f"Name: {d.name}\n"
                 f"Description: {d.description}\n"
                 f"Parameters:({p_str})\n")
        functions += d_str
    functions += ("Copy values exactly from the request. "
                  "For regex parameters use simple patterns, "
                  "e.g. [0-9]+ for numbers, [aeiouAEIOU] for vowels. "
                  "Copy source string exactly from the request\n"
                  "Here are some examples:\n"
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
                  "s: Dina\n\n")
    return functions


class LLM(BaseModel):
    def __init__(self, args: Namespace) -> None:
        self.llm: Small_LLM_Model = Small_LLM_Model()
        self.args: Namespace = args
        self.decoder: Decoder = Decoder(self.llm)

    def solve(self, header: str, request: FunctionCall,
              defs: list[FunctionDefinition]) -> FunctionCallResult:
        try:
            prompt = header + f"Request: {request.prompt}\nFunction: "
            ids = self.llm.encode(prompt).tolist()[0]
            name = self.decoder.choose(ids, [d.name for d in defs])
            prompt += f"{name}\n"
            fdef: FunctionDefinition = next(d for d in defs if d.name == name)
            params: dict[str, Any] = {}
            for pname, spec in fdef.parameters.items():
                prompt += f"{pname}:"
                ids = self.llm.encode(prompt).tolist()[0]
                value = self.decoder.get_value(ids, spec.get("type", ""))
                params[pname] = (value.strip() if isinstance(value, str)
                                 else value)
                shown = (str(value).lower() if isinstance(value, bool)
                         else value)
                prompt += f"{shown}\n"
            return FunctionCallResult(prompt=request.prompt,
                                      name=name, parameters=params)
        except Exception as e:
            raise Exception from e

    def json_output(self) -> None:
        results = []
        with open(self.args.functions_definition, 'r') as f:
            defs = [FunctionDefinition(**d) for d in json.load(f)]
        with open(self.args.input, 'r') as f:
            requests = [FunctionCall(**r) for r in json.load(f)]
        header = build_header(defs)
        for r in requests:
            result = self.solve(header, r, defs)
            results.append(result.model_dump())
        with open(self.args.output, 'w') as f:
            json.dump(results, f, indent=2)
