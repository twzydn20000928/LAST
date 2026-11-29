"""Cross-group consistency temporal alignment (CCTA) for blind extraction."""
import torch


def energy_fallback(corr, nodes, group_frames=4):
    """Find non-overlapping windows whose spacing agrees with their predicted group IDs."""
    scores = corr.abs().mean(-1)
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid correlation energy")
    energy, group_ids = scores.max(-1)
    slots = {}
    for segment in sorted({node["segment"] for node in nodes}):
        ordered = sorted(
            (i for i, node in enumerate(nodes) if node["segment"] == segment),
            key=lambda i: (nodes[i]["end"], nodes[i]["start"]),
        )
        # Maximum total energy of a valid chain ending at each window.
        cumulative = {}
        predecessor = {}
        for position, current in enumerate(ordered):
            cumulative[current] = float(energy[current])
            predecessor[current] = None
            for earlier in ordered[:position]:
                gap = int(group_ids[current] - group_ids[earlier])
                start_distance = nodes[current]["start"] - nodes[earlier]["start"]
                overlaps = nodes[earlier]["end"] >= nodes[current]["start"]
                if gap <= 0 or overlaps or start_distance != group_frames * gap:
                    continue
                candidate = cumulative[earlier] + float(energy[current])
                if candidate > cumulative[current]:
                    cumulative[current] = candidate
                    predecessor[current] = earlier

        current = max(ordered, key=lambda i: (cumulative[i], -nodes[i]["start"]))
        while current is not None:
            group = int(group_ids[current])
            if group not in slots or energy[current] > energy[slots[group]]:
                slots[group] = current
            current = predecessor[current]

    return sum(corr[i, group] for group, i in slots.items()), {
        "route": "energy_spacing", "groups": len(slots)
    }


def align(features, nodes, codes, group_frames=4):
    if not nodes:
        return torch.zeros(codes.shape[1]), {"route": "no_evidence", "groups": 0}
    # One vector of bit correlations for every window and hypothesized original group.
    corr = torch.einsum("nd,gmd->ngm", features.float(), codes.to(features.device).float())
    return align_correlations(corr, nodes, group_frames)


def align_correlations(corr, nodes, group_frames=4):
    if group_frames < 1 or corr.ndim != 3 or corr.shape[0] != len(nodes):
        raise ValueError("Expected positive group duration and one correlation row per window")
    if not nodes:
        return torch.zeros(corr.shape[-1]), {"route": "no_evidence", "groups": 0}

    selected = []
    for segment in sorted({node["segment"] for node in nodes}):
        by_start = {
            node["start"]: i for i, node in enumerate(nodes)
            if node["segment"] == segment and node["end"] - node["start"] + 1 == group_frames
        }
        best = None
        for start in sorted(by_start):
            for first_group in range(corr.shape[1]):
                vectors = []
                for group in range(first_group, corr.shape[1]):
                    window = by_start.get(start + group_frames * (group - first_group))
                    if window is None:
                        break
                    values = corr[window, group]
                    vectors.append(values / values.norm().clamp_min(1e-8))
                length = len(vectors)
                if length < 2:
                    continue
                stack = torch.stack(vectors)
                # Consistent signed bit responses reinforce each other across groups.
                score = float((stack.sum(0).square().sum() - length) / (length - 1))
                rank = (score, length, -start, -first_group)
                if best is None or rank > best[0]:
                    best = rank, stack.mean(0)
        if best is not None:
            selected.append(best)

    if not selected:
        return energy_fallback(corr, nodes, group_frames)
    weights = [max(rank[0], 1e-8) for rank, _ in selected]
    fused = sum(w * vector for w, (_, vector) in zip(weights, selected)) / sum(weights)
    chains = [
        dict(score=score, length=length, start=-neg_start, first_group=-neg_group)
        for (score, length, neg_start, neg_group), _ in selected
    ]
    return fused, {"route": "ccta", "groups": sum(chain["length"] for chain in chains), "chains": chains}
