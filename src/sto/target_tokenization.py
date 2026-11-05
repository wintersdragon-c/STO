from typing import List, Sequence, Tuple

import torch


def normalize_target_suffix(target: str) -> str:
    return target if target.startswith(" ") else f" {target}"


def encode_token_ids(tok, text: str, *, add_special_tokens: bool = True) -> List[int]:
    if hasattr(tok, "encode"):
        try:
            ids = tok.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            ids = tok.encode(text)
    else:
        try:
            encoded = tok(text, add_special_tokens=add_special_tokens)
        except TypeError:
            encoded = tok(text)
        ids = encoded["input_ids"]

    if isinstance(ids, torch.Tensor):
        ids = ids.detach().cpu().tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(idx) for idx in ids]


def contextual_suffix_token_ids(
    tok,
    prefix_text: str,
    suffix_text: str,
    *,
    add_special_tokens: bool = True,
) -> List[int]:
    prefix_ids = encode_token_ids(
        tok,
        prefix_text,
        add_special_tokens=add_special_tokens,
    )
    full_ids = encode_token_ids(
        tok,
        f"{prefix_text}{suffix_text}",
        add_special_tokens=add_special_tokens,
    )
    if len(full_ids) < len(prefix_ids):
        raise ValueError(
            "Full prompt+target tokenization is shorter than prompt tokenization: "
            f"prompt={prefix_text!r}, suffix={suffix_text!r}"
        )
    suffix_ids = full_ids[len(prefix_ids) :]
    if not suffix_ids and suffix_text:
        return encode_token_ids(tok, suffix_text, add_special_tokens=False)
    return suffix_ids


def contextual_target_token_ids(tok, prefix_text: str, target: str) -> List[int]:
    return contextual_suffix_token_ids(
        tok,
        prefix_text,
        normalize_target_suffix(target),
        add_special_tokens=True,
    )


def target_prefix_text_for_contextual_ids(
    tok,
    prefix_text: str,
    normalized_target: str,
    target_prefix_ids: Sequence[int],
) -> str:
    target_prefix_ids = [int(idx) for idx in target_prefix_ids]
    if not target_prefix_ids:
        return ""

    best_match = None
    for end in range(len(normalized_target) + 1):
        candidate = normalized_target[:end]
        try:
            candidate_ids = contextual_suffix_token_ids(
                tok,
                prefix_text,
                candidate,
                add_special_tokens=True,
            )
        except Exception:
            continue
        if candidate_ids == target_prefix_ids:
            best_match = candidate

    if best_match is not None:
        return best_match

    decoded = tok.decode(target_prefix_ids)
    if normalized_target.startswith(" ") and decoded and not decoded.startswith(" "):
        candidate = f" {decoded}"
        if contextual_suffix_token_ids(tok, prefix_text, candidate) == target_prefix_ids:
            return candidate
    return decoded


def contextual_target_supervision(
    tok,
    prefix_text: str,
    target: str,
) -> Tuple[List[int], str]:
    normalized_target = normalize_target_suffix(target)
    target_ids = contextual_suffix_token_ids(
        tok,
        prefix_text,
        normalized_target,
        add_special_tokens=True,
    )
    target_prefix_text = target_prefix_text_for_contextual_ids(
        tok,
        prefix_text,
        normalized_target,
        target_ids[:-1],
    )
    return target_ids, target_prefix_text
