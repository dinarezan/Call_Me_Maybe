import argparse
from llm_sdk import Small_LLM_Model
from .llm import LLM
from .model import FunctionCall

def argument_parser() ->argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calls.json")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = argument_parser()
        llm = LLM(args)
        llm.prompt()
    except Exception as e:
        print(e)
