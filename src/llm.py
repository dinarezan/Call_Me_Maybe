from llm_sdk import Small_LLM_Model
import json
from typing import Any
from .model import FunctionDefinition, FunctionCall, FunctionCallResult
from argparse import Namespace
from .decoder import Decoder

def build_header(defs: list[FunctionDefinition]) -> str:
    functions = "Available functions:\n"
    for d in defs:
        d = d.model_dump()
        params: dict[str, dict[str, str]] = d.get('parameters')
        p_str = ", ".join(f"{key}: <type: {type.get('type')}>"
                          for key, type in params.items())
        d_str = (f"Name: {d.get('name')}\n"
                         f"Description: {d.get('description')}\n"
                         f"Parameters:({p_str})\n")
        functions += d_str
    functions += ("Copy values exactly from the request. For regex parameters use "
              "simple patterns, e.g. [0-9]+ for numbers, [aeiouAEIOU] for vowels.\n"
              "Request: What is the sum of 2 and 3.7?\n"
              "Function: fn_add_numbers\n"
              "a: 2\n"
              "b: 3.7\n")
    return functions

class LLM():
    def __init__(self, args: Namespace) -> None:
        self.llm = Small_LLM_Model()
        self.args = args
        self.decoder = Decoder(self.llm)

    def solve(self, header: str, request: FunctionCall,
              defs: list[FunctionDefinition]) -> FunctionCallResult:
        r = request.model_dump()
        prompt = header + f"Request: {r.get('prompt')}\nFunction: "
        ids = self.llm.encode(prompt).tolist()[0]
        name = self.decoder.choose(ids, [d.name for d in defs])
        prompt += f"{name}\n"
        fdef: FunctionDefinition = next(d for d in defs if d.name == name)
        params: dict[str, Any] = {}
        for pname, spec in fdef.parameters.items():
            prompt += f"{pname}: "
            ids = self.llm.encode(prompt).tolist()[0]
            # value = self.decoder.get_value(ids, spec.get("type", ""))
            value = ""
            params[pname] = value
            shown = str(value) if isinstance(value, bool) else value
            prompt += f"{shown}\n"
        return FunctionCallResult(prompt=r.get('prompt'), name=name, parameters=params)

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
        print(header)
        with open(self.args.output, 'w') as f:
            json.dump(results, f, indent=4)
