import argparse
import json
from pathlib import Path
from pydantic import ValidationError
from llm_sdk import Small_LLM_Model
from .llm import LLM
from .decoder import Decoder


def argument_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calling_results.json")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        args = argument_parser()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        model = Small_LLM_Model()
        llm = LLM(llm=model, args=args, decoder=Decoder(llm=model))
        llm.json_output()
    except FileNotFoundError as e:
        print("FileNotFoundError:", e)
    except json.JSONDecodeError as e:
        print("JSONDecodeError caught:", e)
    except ValidationError as e:
        print(f"Validation error caught: {e.error_count()} error(s)")
        for error in e.errors():
            attr = error['loc']
            print(f"{attr[0]}: {error['msg']} [{error['type']}]")
    except TypeError as e:
        print("TypeError caught:", e)
    except Exception as e:
        print("Unexpected error occured:", e)
