from llm_sdk import Small_LLM_Model
import json
from .model import FunctionDefinition, FunctionCall, FunctionCallResult
from argparse import Namespace
import numpy as np


class LLM():
    def __init__(self, args: Namespace):
        self.llm = Small_LLM_Model()
        self.args = args

    def choose_name(self, ctx: list[int], names: list[str]) -> str:
        """Pick one of `names` token by token, masking all other tokens."""
        def pick(logits: list[float], allowed: list[int]) -> int:
            if not allowed:
                raise ValueError("No allowed tokens to choose from")
            idx = np.array(allowed, dtype=np.int64)
            arr = np.asarray(logits, dtype=np.float64)
            scores = np.full(arr.shape, -np.inf)
            scores[idx] = arr[idx]
            return int(scores.argmax())

        seqs = {n: self.llm.encode(" " + n).tolist()[0] for n in names}
        out: list[int] = []
        while True:
            alive = [n for n, s in seqs.items() if s[:len(out)] == out]
            if len(alive) == 1 and len(seqs[alive[0]]) == len(out):
                return alive[0]
            allowed = list({seqs[n][len(out)] for n in alive
                            if len(seqs[n]) > len(out)})
            out.append(pick(self.llm.get_logits_from_input_ids(ctx + out),
                            allowed))

    def prompt(self):
        with open(self.args.functions_definition, 'r') as f:
            functions_def = json.load(f)
        
        f_names: list[str] = []
        for f_def in functions_def:
            FunctionDefinition(**f_def)
            f_names.append(f_def['name'])

        functions_prompt = (
            "For each request, answer with the name of the function to call.\n\n"
            "Request: What is the sum of 2 and 3?\n"
            "Function: fn_add_numbers\n\n"
        )

        with open(self.args.input, 'r') as f:
            user_prompts = json.load(f)
        results: list[dict] = []
        for prompt in user_prompts:
            func_call = FunctionCall(**prompt)
            user_query = func_call.prompt
            full_prompt = f"{functions_prompt}Request: {user_query}\nFunction:"
            ids: list[int] = self.llm.encode(full_prompt).tolist()[0]
            name: str = self.choose_name(ids, f_names)
            params = {}
            res = FunctionCallResult(prompt=prompt['prompt'], name=name, parameters=params)
            results.append(res.model_dump())
        with open(self.args.output, 'w') as f:
            json.dump(results, f, indent=2)
            
