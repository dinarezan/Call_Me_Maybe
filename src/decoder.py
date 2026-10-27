import numpy as np
from numpy.typing import NDArray
import json
from re import Pattern, compile
from typing import Any
from pydantic import BaseModel, ConfigDict, Field
from llm_sdk import Small_LLM_Model
from .trie import Trie


class Prefix(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    INT_PREFIX: Pattern[str] = compile(r' ?-?[0-9]*')
    INT_DONE: Pattern[str] = compile(r' ?-?[0-9]+')
    NUMBER_PREFIX: Pattern[str] = compile(r' ?-?[0-9]*(\.[0-9]*)?')
    NUMBER_DONE: Pattern[str] = compile(r' ?-?[0-9]+(\.[0-9]+)?')
    NEWLINE: Pattern[str] = compile(r'\n+')
    NUMBER_TOKEN: Pattern[str] = compile(r' ?[-0-9.]+')


def masked_argmax(logits: NDArray[np.float64],
                  allowed: NDArray[np.int64]) -> int:
    if allowed.size == 0:
        raise ValueError("masked_argmax has no allowed tokens to choose from")
    scores = np.full(logits.shape[0], -np.inf)
    scores[allowed] = logits[allowed]
    return int(scores.argmax())


class Decoder(BaseModel):
    """Generates function names and typed values under constraints."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: Small_LLM_Model
    prefix: Prefix = Field(default_factory=Prefix)
    vocab: dict[int, str] = Field(default_factory=dict)
    number_ids: list[int] = Field(default_factory=list)
    newline_arr: NDArray[np.int64] = Field(
        default_factory=lambda: np.array([], dtype=np.int64))
    string_arr: NDArray[np.int64] = Field(
        default_factory=lambda: np.array([], dtype=np.int64))
    string_nl_arr: NDArray[np.int64] = Field(
        default_factory=lambda: np.array([], dtype=np.int64))
    stop_set: set[int] = Field(default_factory=set)

    def model_post_init(self, __context: Any) -> None:
        """Build the vocabulary table and the token masks once."""
        self.vocab = self._get_vocabulary()
        items = self.vocab.items()
        stop = [t for t, s in items if "\n" in s]
        string = [t for t, s in items if "\n" not in s and "\r" not in s]
        self.number_ids = [t for t, s in items
                           if self.prefix.NUMBER_TOKEN.fullmatch(s)]
        self.newline_arr = np.array(
            [t for t, s in items if self.prefix.NEWLINE.fullmatch(s)],
            dtype=np.int64)
        self.string_arr = np.array(string, dtype=np.int64)
        self.string_nl_arr = np.array(string + stop, dtype=np.int64)
        self.stop_set = set(stop)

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
        options.append("unknown")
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
            if tid in self.stop_set:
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
