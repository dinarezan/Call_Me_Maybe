from pydantic import BaseModel, ConfigDict


class Node(BaseModel):
    """Defines a node for use in a trie."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    children: dict[int, "Node"] = {}


class Trie(BaseModel):
    """Prefix tree for efficient storing and retrieving integer keys."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    root: Node = Node()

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
