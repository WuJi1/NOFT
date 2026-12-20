"""Gradient-guided fixed-size grouping for OFT-Null Cayley blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch

from config.methods import oftnull


@dataclass(frozen=True)
class GroupingResult:
    """A fixed-size partition and its retained dense-gradient energy."""

    blocks: List[List[int]]
    order: torch.Tensor
    score: float
    retention: float
    restart: int


def cayley_skew_gradient(h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Return ``G_S - G_S.T`` for ``G_S = H Z.T``.

    At the identity, the packed dense Cayley-parameter gradient differs from
    this matrix only by a global sign/scale, which cannot affect grouping by
    squared edge weights.
    """

    if h.ndim != 2 or z.ndim != 2 or h.shape != z.shape:
        raise ValueError(
            f"H and Z must be same-shaped matrices, got {tuple(h.shape)} and {tuple(z.shape)}."
        )
    dense = h @ z.transpose(0, 1)
    return dense - dense.transpose(0, 1)


def partition_score(affinity: torch.Tensor, blocks: Sequence[Sequence[int]]) -> float:
    """Return the upper-triangular within-block affinity sum."""

    score = 0.0
    for block in blocks:
        index = torch.as_tensor(block, device=affinity.device, dtype=torch.long)
        submatrix = affinity.index_select(0, index).index_select(1, index)
        score += float(torch.triu(submatrix, diagonal=1).sum().item())
    return score


def _topk_choice(
    values: torch.Tensor,
    *,
    topk: int,
    generator: torch.Generator,
    randomized: bool,
) -> int:
    if values.numel() == 0:
        raise ValueError("Cannot choose from an empty candidate set.")
    k = min(max(1, int(topk)), int(values.numel()))
    candidates = torch.topk(values, k=k, largest=True, sorted=True).indices
    if not randomized or k == 1:
        return int(candidates[0].item())
    selected = torch.randint(
        k,
        (1,),
        generator=generator,
        device=values.device,
    )
    return int(candidates[int(selected.item())].item())


def _choose_seed_edge(
    affinity: torch.Tensor,
    remaining: Sequence[int],
    *,
    topk: int,
    generator: torch.Generator,
    randomized: bool,
    chunk_size: int,
) -> tuple[int, int]:
    """Choose a top-k upper-triangular edge without materializing n x n."""

    device = affinity.device
    remaining_index = torch.tensor(remaining, device=device, dtype=torch.long)
    count = int(remaining_index.numel())
    keep = min(max(1, int(topk)), count * (count - 1) // 2)
    best_values = torch.empty(0, device=device, dtype=affinity.dtype)
    best_pairs = torch.empty(0, 2, device=device, dtype=torch.long)
    columns = torch.arange(count, device=device)

    for start in range(0, count, max(1, int(chunk_size))):
        end = min(count, start + max(1, int(chunk_size)))
        row_nodes = remaining_index[start:end]
        values = affinity.index_select(0, row_nodes).index_select(1, remaining_index)
        row_positions = torch.arange(start, end, device=device)
        valid = columns[None, :] > row_positions[:, None]
        valid_count = int(valid.sum().item())
        if valid_count == 0:
            continue
        local_keep = min(keep, valid_count)
        flat_values = values.masked_fill(~valid, float("-inf")).reshape(-1)
        local_values, local_flat = torch.topk(flat_values, k=local_keep)
        local_rows = local_flat // count + start
        local_columns = local_flat % count
        local_pairs = torch.stack(
            (remaining_index[local_rows], remaining_index[local_columns]),
            dim=1,
        )
        combined_values = torch.cat((best_values, local_values))
        combined_pairs = torch.cat((best_pairs, local_pairs), dim=0)
        retained = min(keep, int(combined_values.numel()))
        best_values, retained_indices = torch.topk(combined_values, k=retained)
        best_pairs = combined_pairs.index_select(0, retained_indices)

    if best_pairs.numel() == 0:
        raise RuntimeError("Failed to find a seed edge in the remaining graph.")
    choice = 0
    if randomized and best_pairs.shape[0] > 1:
        choice = int(
            torch.randint(
                best_pairs.shape[0],
                (1,),
                generator=generator,
                device=device,
            ).item()
        )
    return int(best_pairs[choice, 0].item()), int(best_pairs[choice, 1].item())


def _greedy_partition(
    affinity: torch.Tensor,
    block_size: int,
    *,
    generator: torch.Generator,
    randomized: bool,
    candidate_topk: int,
    scan_chunk_size: int,
) -> List[List[int]]:
    dimension = int(affinity.shape[0])
    remaining = list(range(dimension))
    blocks: List[List[int]] = []

    while remaining:
        if len(remaining) == block_size:
            blocks.append(remaining.copy())
            break

        left_seed, right_seed = _choose_seed_edge(
            affinity,
            remaining,
            topk=candidate_topk,
            generator=generator,
            randomized=randomized,
            chunk_size=scan_chunk_size,
        )
        block = [left_seed, right_seed]
        if candidate_topk == 1 and block_size > 2:
            # Algorithm 2 only needs the marginal gain for each coordinate.
            # Adding the new column once avoids re-reading a dense d x d
            # matrix at every step on the full 12288-dimensional first task.
            gain = affinity[:, left_seed] + affinity[:, right_seed]
            excluded = torch.ones(dimension, dtype=torch.bool, device=affinity.device)
            excluded[remaining] = False
            excluded[block] = True
            gain.masked_fill_(excluded, -torch.inf)
            additions = []
            for _ in range(block_size - 2):
                node = gain.argmax().view(1)
                additions.append(node)
                gain.add_(affinity.index_select(1, node).flatten())
                gain.index_fill_(0, node, -torch.inf)
            block.extend(torch.cat(additions).tolist())
            used = set(block)
            remaining = [node for node in remaining if node not in used]
            blocks.append(block)
            continue
        # Keep the candidates in exactly the same order as ``remaining`` while
        # avoiding ``node not in block`` (a linear Python list lookup) for every
        # node at every block-growth step. At m~=10k and b~=300 that membership
        # loop dominates the otherwise GPU-resident grouping.
        candidates = [
            node for node in remaining if node != left_seed and node != right_seed
        ]

        while len(block) < block_size:
            candidate_index = torch.tensor(
                candidates, device=affinity.device, dtype=torch.long
            )
            block_index = torch.tensor(block, device=affinity.device, dtype=torch.long)
            strengths = affinity.index_select(0, candidate_index).index_select(1, block_index).sum(dim=1)
            choice = _topk_choice(
                strengths,
                topk=candidate_topk,
                generator=generator,
                randomized=randomized,
            )
            block.append(candidates.pop(choice))

        remaining = candidates
        blocks.append(block)

    return blocks


def refine_cross_block_swaps(
    affinity: torch.Tensor,
    blocks: Sequence[Sequence[int]],
    *,
    tolerance: float = 1e-12,
    max_swaps: int = oftnull.GROUPING_MAX_SWAPS,
    scan_chunk_size: int = 1024,
) -> List[List[int]]:
    """Best-improvement swaps with cached node-to-block affinity sums."""

    refined = [list(block) for block in blocks]
    if len(refined) <= 1 or max_swaps <= 0:
        return refined

    dimension = int(affinity.shape[0])
    block_size = len(refined[0])
    if block_size == 0 or any(len(block) != block_size for block in refined):
        raise ValueError("Swap refinement requires equally sized non-empty blocks.")
    flat_nodes = [node for block in refined for node in block]
    if sorted(flat_nodes) != list(range(dimension)):
        raise ValueError("Swap refinement blocks must partition every affinity node exactly once.")

    device = affinity.device
    labels = torch.empty(dimension, device=device, dtype=torch.long)
    for block_id, block in enumerate(refined):
        labels[torch.tensor(block, device=device, dtype=torch.long)] = block_id

    ordered = torch.tensor(flat_nodes, device=device, dtype=torch.long)
    node_to_block = (
        affinity.index_select(1, ordered)
        .reshape(dimension, len(refined), block_size)
        .sum(dim=2)
    )
    node_ids = torch.arange(dimension, device=device)
    scan_chunk_size = max(1, int(scan_chunk_size))

    for _ in range(int(max_swaps)):
        own_affinity = node_to_block[node_ids, labels]
        best_gain = float(tolerance)
        best_nodes = None
        for start in range(0, dimension, scan_chunk_size):
            end = min(dimension, start + scan_chunk_size)
            left_nodes = node_ids[start:end]
            left_labels = labels[start:end]
            # First term: S[i, block(j)]. Second term: S[j, block(i)].
            left_to_right = node_to_block[start:end].index_select(1, labels)
            right_to_left = node_to_block.index_select(1, left_labels).transpose(0, 1)
            gains = (
                left_to_right
                + right_to_left
                - own_affinity[start:end, None]
                - own_affinity[None, :]
                - 2.0 * affinity[start:end]
            )
            valid = (
                node_ids[None, :] > left_nodes[:, None]
            ) & left_labels[:, None].ne(labels[None, :])
            gains.masked_fill_(~valid, float("-inf"))
            chunk_gain, chunk_flat = gains.reshape(-1).max(dim=0)
            gain = float(chunk_gain.item())
            if gain > best_gain:
                best_gain = gain
                best_nodes = (
                    start + int(chunk_flat.item()) // dimension,
                    int(chunk_flat.item()) % dimension,
                )

        if best_nodes is None:
            break
        left_node, right_node = best_nodes
        left_id = int(labels[left_node].item())
        right_id = int(labels[right_node].item())
        left_pos = refined[left_id].index(left_node)
        right_pos = refined[right_id].index(right_node)
        refined[left_id][left_pos], refined[right_id][right_pos] = right_node, left_node

        # Only the two changed block columns need updating after a swap.
        remove_left_add_right = affinity[:, right_node] - affinity[:, left_node]
        node_to_block[:, left_id].add_(remove_left_add_right)
        node_to_block[:, right_id].sub_(remove_left_add_right)
        labels[left_node] = right_id
        labels[right_node] = left_id

    return refined


def gradient_guided_partition(
    affinity: torch.Tensor,
    block_size: int,
    *,
    restarts: int = oftnull.GROUPING_RESTARTS,
    candidate_topk: int = oftnull.GROUPING_CANDIDATE_TOPK,
    max_swaps: int = oftnull.GROUPING_MAX_SWAPS,
    seed: int = 0,
    device: torch.device | str = "cpu",
    scan_chunk_size: int = 1024,
) -> GroupingResult:
    """Group coordinates greedily, with optional restarts and swap refinement."""

    if affinity.ndim != 2 or affinity.shape[0] != affinity.shape[1]:
        raise ValueError(f"Affinity must be square, got {tuple(affinity.shape)}.")
    dimension = int(affinity.shape[0])
    block_size = int(block_size)
    if block_size < 2 or block_size > dimension or dimension % block_size != 0:
        raise ValueError(
            f"block_size must divide dimension and satisfy 2 <= b <= m; got m={dimension}, b={block_size}."
        )
    if not torch.isfinite(affinity).all():
        raise ValueError("Affinity contains NaN or Inf values.")
    work_device = torch.device(device)
    affinity = affinity.detach().to(
        device=work_device,
        dtype=torch.float32,
        copy=True,
    )
    affinity.fill_diagonal_(0.0)
    if float(affinity.min().item()) < -1e-12:
        raise ValueError("Affinity must be non-negative.")
    affinity.clamp_min_(0.0)

    generator = torch.Generator(device=work_device)
    generator.manual_seed(int(seed))
    best_blocks: List[List[int]] | None = None
    best_score = float("-inf")
    best_restart = 0
    for restart in range(max(1, int(restarts))):
        blocks = _greedy_partition(
            affinity,
            block_size,
            generator=generator,
            randomized=restart > 0,
            candidate_topk=candidate_topk,
            scan_chunk_size=scan_chunk_size,
        )
        blocks = refine_cross_block_swaps(
            affinity,
            blocks,
            max_swaps=max_swaps,
            scan_chunk_size=scan_chunk_size,
        )
        score = partition_score(affinity, blocks)
        if score > best_score:
            best_score = score
            best_blocks = blocks
            best_restart = restart

    assert best_blocks is not None
    order = torch.tensor([node for block in best_blocks for node in block], dtype=torch.long)
    total = float(torch.triu(affinity, diagonal=1).sum().item())
    retention = best_score / total if total > 0.0 else 0.0
    return GroupingResult(
        blocks=best_blocks,
        order=order,
        score=best_score,
        retention=retention,
        restart=best_restart,
    )
