import numpy as np
from numpy.typing import NDArray
import json
from re import Pattern, compile
from pydantic import BaseModel
from llm_sdk import Small_LLM_Model
from .trie import Trie


class Prefix(BaseModel):
    def __init__(self) -> None:
        self.INT_PREFIX: Pattern[str] = compile(r' ?-?[0-9]*')
        self.INT_DONE: Pattern[str] = compile(r' ?-?[0-9]+')
        self.NUMBER_PREFIX: Pattern[str] = compile(r' ?-?[0-9]*(\.[0-9]*)?')
        self.NUMBER_DONE: Pattern[str] = compile(r' ?-?[0-9]+(\.[0-9]+)?')
        self.NEWLINE: Pattern[str] = compile(r'\n+')
        self.NUMBER_TOKEN: Pattern[str] = compile(r' ?[-0-9.]+')


def masked_argmax(logits: NDArray[np.float64],
                  allowed: NDArray[np.int64]) -> int:
    if allowed.size == 0:
        raise ValueError("masked_argmax has no allowed tokens to choose from")
    scores = np.full(logits.shape[0], -np.inf)
    scores[allowed] = logits[allowed]
    return int(scores.argmax())


class Decoder(BaseModel):
    def __init__(self, llm: Small_LLM_Model) -> None:
        self.llm: Small_LLM_Model = llm
        self.vocab: dict[int, str] = self._get_vocabulary()
        self.prefix: Prefix = Prefix()
        items = self.vocab.items()
        stop = [t for t, s in items if "\n" in s]
        string = [t for t, s in items if "\n" not in s and "\r" not in s]
        self.number_ids: list[int] = [t for t, s in items
                                      if self.prefix.NUMBER_TOKEN.fullmatch(s)]
        self.newline_arr: NDArray[np.int64] = np.array(stop, dtype=np.int64)
        self.string_arr: NDArray[np.int64] = np.array(string, dtype=np.int64)
        self.string_nl_arr: NDArray[np.int64] = np.array(string + stop,
                                                         dtype=np.int64)
        self.newline_set: set[int] = set(stop)

    def _get_vocabulary(self) -> dict[int, str]:
        vocab_path = self.llm.get_path_to_vocab_file()
        my_vocabulary = {}
        with open(vocab_path, 'r') as f:
            vocab: dict[str, int] = json.load(f)
        for tid in vocab.values():
            text = self.llm.decode([tid])
            if text and "\ufffd" not in text:
                my_vocabulary[tid] = text
        return my_vocabulary

    def _logits(self, ids: list[int]) -> NDArray[np.float64]:
        logits = self.llm.get_logits_from_input_ids(ids)
        return np.asarray(logits, dtype=np.float64)

    def _allowed(self, type: str, result: str) -> NDArray[np.int64]:
        if type == "string":
            return self.string_nl_arr if result.strip() else self.string_arr
        prefix, done = ((self.prefix.NUMBER_PREFIX, self.prefix.NUMBER_DONE)
                        if type == "number"
                        else (self.prefix.INT_PREFIX, self.prefix.INT_DONE))
        ids: list[int] = []
        for t in self.number_ids:
            if prefix.fullmatch(result + self.vocab[t]):
                ids.append(t)
        arr = np.array(ids, dtype=np.int64)
        if done.fullmatch(result):
            return np.concatenate([arr, self.newline_arr])
        else:
            return arr

    def choose(self, ids: list[int], options: list[str]) -> str:
        """Pick one of `names` token by token, masking all other tokens."""
        if not options:
            raise Exception("No available options to choose from.")
        out: list[int] = []
        allowed = [self.llm.encode(o).tolist()[0] for o in options]
        trie = Trie()
        for a in allowed:
            trie.add(a)
        while True:
            children = trie.get_children(out)
            if not children:
                break
            logits = self._logits(ids + out)
            candidates = np.asarray(children, dtype=np.int64)
            out.append(masked_argmax(logits, candidates))
        return self.llm.decode(out)

    def get_value(self, ids: list[int], type: str) -> str | float | int:
        if type == "boolean":
            return self.choose(ids, ["true", "false"]) == "true"
        if type not in ("number", "string", "integer"):
            raise TypeError(f"Unsupported parameter type {type}")
        out: list[int] = []
        result: str = ""
        while True:
            logits = self._logits(ids + out)
            allowed = self._allowed(type, result)
            tid = masked_argmax(logits, allowed)
            if tid in self.newline_set:
                result += self.vocab[tid].split('\n')[0]
                break
            out.append(tid)
            result += self.vocab[tid]
        if type == "string":
            return result
        try:
            return float(result) if type == "number" else int(result)
        except ValueError as e:
            raise ValueError(f"Could not build a {type} from {result}") from e
