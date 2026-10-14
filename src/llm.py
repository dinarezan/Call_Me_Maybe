from llm_sdk import Small_LLM_Model
import json
from .model import FunctionDefinition, FunctionCall
from argparse import Namespace
import torch
import torch.nn.functional as F


class LLM():
    def __init__(self, args: Namespace):
        self.llm = Small_LLM_Model()
        self.args = args

    def prompt(self):
        with open(self.args.functions_definition, 'r') as f:
            functions_def = json.load(f)
        functions_prompt = "You are an AI assistant that performs function calling."
        "Here are the available functions:\n"
        for f_def in functions_def:
            FunctionDefinition(**f_def)
            functions_prompt += (
                f" - Function: {f_def['name']}\n"
                f"   Description: {f_def['description']}\n"
                f"   Parameters: {json.dumps(f_def['parameters'])}\n\n"
            )

        with open(self.args.input, 'r') as f:
            user_prompts = json.load(f)
        for prompt in user_prompts:
            FunctionCall(**prompt)
            user_query = prompt['prompt']

            full_prompt = (
                f"{functions_prompt}"
                f"User Prompt: {user_query}\n"
                f"Output JSON: {{\"prompt\": \"{user_query}\", \"name\": \""
            )

            text = full_prompt
            for i in range(15):
                ids = self.llm.encode(text)
                logits = self.llm.get_logits_from_input_ids(ids.tolist()[0])
                logits_tensor = torch.tensor(logits)
                probabilities = F.softmax(logits_tensor, dim=0)
                max_p = probabilities.argmax()
                text += self.llm.decode(max_p)
            print(text)
