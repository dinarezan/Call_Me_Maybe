import argparse
from llm_sdk import Small_LLM_Model
import torch
import torch.nn.functional as F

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
        llm = Small_LLM_Model()
        # vocabulary = llm.get_path_to_vocab_file()
        text = "Who are you?"
        for i in range(15):
            ids_list = llm._tokenizer.encode(text)
            logits = llm.get_logits_from_input_ids(ids_list)
            logits_tensor = torch.tensor(logits)
            probabilities = F.softmax(logits_tensor, dim=0)
            max_p = probabilities.argmax()
            text += llm.decode(max_p)
            print(text)
    except Exception as e:
        print(e)
