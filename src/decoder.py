import numpy as np
from typing import Any
from llm_sdk import Small_LLM_Model
class Decoder():
    def __init__(self, llm: Small_LLM_Model) -> None:
        self.llm = llm

    def choose(self, ids: list[int], names: list[str]) -> str:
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
            out.append(pick(self.llm.get_logits_from_input_ids(ids + out),
                            allowed))
    def get_value(self, ids: list[int], type: str) -> Any:
        return "not yet generated"
