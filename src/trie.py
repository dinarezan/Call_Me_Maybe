from pydantic import BaseModel


class Node(BaseModel):
    def __init__(self) -> None:
        """Defines a node for use in a trie."""
        self.children: dict[int, Node] = {}


class Trie(BaseModel):
    def __init__(self) -> None:
        self.root: Node = Node()

    def add(self, data: list[int]) -> None:
        current_node = self.root
        for token in data:
            if token not in current_node.children.keys():
                current_node.children[token] = Node()
            current_node = current_node.children[token]

    def get_children(self, prefix: list[int]) -> list[int]:
        current_node = self.root
        for token in prefix:
            if token in current_node.children.keys():
                current_node = current_node.children[token]
        return list(current_node.children.keys())
