"""Prompt guidance and the observation-based branch rule for CAGE COAs."""

from collections import Counter


DIVERSITY_STRATEGIES = ("strategy", "summary", "branch")
STRATEGY_PROFILES = (
    ("investigation-first", "Prioritize investigating suspicious activity. Use observations and targeted "
     "analysis to localize compromise before choosing disruptive remedies. Intervene promptly when "
     "the evidence indicates a serious threat."),
    ("deception-first", "Prioritize defensive decoys that can reveal or slow hostile activity. Use the "
     "resulting observations to revise your placements and decide when containment or recovery is necessary."),
    ("continuity-first", "Prioritize keeping the operational service available. Focus defensive attention "
     "on the operational server and systems that support it. Prefer lower-disruption responses when "
     "they offer adequate protection, and restore systems if necessary to maintain service."),
)


def action_key(action):
    return action["action"], action["hostname"]


def summarize_trace(trace):
    counts = Counter(action["action"] for action in trace)
    targets = Counter(action["hostname"] for action in trace if action["hostname"])
    highlights = []
    for turn, action in enumerate(trace, 1):
        if action["action"] not in {"Sleep", "Monitor"}:
            highlights.append(f"turn {turn} {action['action']} {action['hostname'] or ''}".rstrip())
    count_text = ", ".join(f"{action} ×{count}" for action, count in counts.most_common())
    target_text = ", ".join(f"{host} ×{count}" for host, count in targets.most_common(4))
    return (f"actions {count_text}; top targets {target_text or 'none'}; first targeted decisions "
            + (", ".join(highlights[:5]) or "none"))


def coa_guidance(strategy, attempt, previous_traces):
    if strategy == "strategy":
        profile, instructions = STRATEGY_PROFILES[(attempt - 1) % len(STRATEGY_PROFILES)]
        return profile, f"Defensive priority for this rollout: {profile}. {instructions}"
    if strategy == "summary" and previous_traces:
        summaries = "\n".join(
            f"COA {index}: {summarize_trace(trace)}" for index, trace in enumerate(previous_traces, 1)
        )
        return None, (
            "Earlier courses of action for this task:\n" + summaries + "\n"
            "Pursue a materially different defensive approach. Change the defensive priority, "
            "target selection, or timing when the current observations support it. Keep responding "
            "to the incident and avoid changes made solely to vary an action."
        )
    return None, ""


def branch_point(rollout):
    """Use the first actionable Blue observation, or the opening decision in quiet episodes."""
    for turn in rollout:
        if any(host["activity"] == "Exploit" or host["compromised"] in {"User", "Privileged"}
               for host in turn["observation"]):
            return turn["turn"], "first exploit alert or suspected compromise"
    return 1, "no qualifying alert before a decision, so branched at the opening decision"
