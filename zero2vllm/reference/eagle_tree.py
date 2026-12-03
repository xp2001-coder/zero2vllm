"""Causal draft-tree layout and one-round greedy verification on CPU."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DraftNode:
    """One packed token and its parent row, or None for a root candidate."""

    token_id: int
    parent: int | None


@dataclass(frozen=True)
class TreeLayout:
    paths: tuple[tuple[int, ...], ...]
    position_ids: tuple[int, ...]
    attention_mask: tuple[tuple[bool, ...], ...]


def tree_layout(nodes, prefix_length):
    """Build rows over committed prefix columns followed by packed draft columns."""
    if type(prefix_length) is not int or prefix_length < 0:
        raise ValueError("prefix_length must be a nonnegative integer")
    nodes = tuple(nodes)
    paths = []
    siblings = set()
    for row, node in enumerate(nodes):
        if not isinstance(node, DraftNode) or type(node.token_id) is not int or node.token_id < 0:
            raise ValueError("draft nodes must contain nonnegative integer token IDs")
        parent = node.parent
        if parent is not None and (type(parent) is not int or not 0 <= parent < row):
            raise ValueError("a parent must refer to an earlier draft row")
        key = (parent, node.token_id)
        if key in siblings:
            raise ValueError("candidate token IDs must be unique among siblings")
        siblings.add(key)
        ancestors = () if parent is None else paths[parent]
        paths.append((*ancestors, row))

    prefix_columns = (True,) * prefix_length
    masks = []
    for path in paths:
        visible = set(path)
        masks.append(prefix_columns + tuple(column in visible for column in range(len(nodes))))
    return TreeLayout(
        paths=tuple(paths),
        position_ids=tuple(prefix_length + len(path) - 1 for path in paths),
        attention_mask=tuple(masks),
    )


def verify_tree_greedy(target_next_id, nodes, *, prefix=(), max_tokens=None, eos_token_id=None):
    """Score the root and ancestry contexts. Commit the target's greedy path."""
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 0):
        raise ValueError("max_tokens must be a nonnegative integer or None")
    prefix = tuple(prefix)
    if any(type(token) is not int or token < 0 for token in prefix):
        raise ValueError("prefix must contain nonnegative integer token IDs")
    if eos_token_id is not None and (type(eos_token_id) is not int or eos_token_id < 0):
        raise ValueError("eos_token_id must be a nonnegative integer or None")
    nodes = tuple(nodes)
    layout = tree_layout(nodes, len(prefix))
    children = {(node.parent, node.token_id): row for row, node in enumerate(nodes)}
    parents = {node.parent for node in nodes}

    contexts = []
    if max_tokens != 0:
        contexts = [prefix]
        contexts.extend(prefix + tuple(nodes[row].token_id for row in path) for path in layout.paths)
    target_choices = [target_next_id(context) for context in contexts]
    if any(type(token) is not int or token < 0 for token in target_choices):
        raise ValueError("target must return nonnegative integer token IDs")

    output, accepted_rows = [], []
    parent = None
    extra_kind = None
    extra_token = None
    while max_tokens is None or len(output) < max_tokens:
        choice = target_choices[0 if parent is None else parent + 1]
        child = children.get((parent, choice))
        output.append(choice)
        if child is None:
            if not nodes:
                extra_kind = "target_only"
            else:
                extra_kind = "correction" if parent in parents else "bonus"
            extra_token = choice
            break
        accepted_rows.append(child)
        parent = child
        if choice == eos_token_id:
            break

    finish_reason = None
    if output and output[-1] == eos_token_id:
        finish_reason = "eos"
    elif max_tokens is not None and len(output) >= max_tokens:
        finish_reason = "length"
    return {
        "output_ids": output,
        "accepted_rows": accepted_rows,
        "target_contexts": contexts,
        "target_choices": target_choices,
        "target_score_rows": len(target_choices),
        "extra_kind": extra_kind,
        "extra_token_id": extra_token,
        "finish_reason": finish_reason,
    }
