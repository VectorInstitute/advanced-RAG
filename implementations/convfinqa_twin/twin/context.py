"""Query building and conversation memory, shared by the replay and the free retrieval sweep.

Query modes (what text is searched)
    raw      the current question only
    history  every earlier question + the current one
    recent   the last two earlier questions + the current one (less noise on long conversations)
    focus    the current question twice + every earlier question (current words weigh more)

Memory (what the conversation has already shown us)
    A conversation is about ONE report page, so pages that ranked well on earlier turns are
    good candidates now. ``PageMemory`` keeps a decayed reciprocal-rank score per page and
    blends it with this turn's ranking, so a turn that is vague on its own ("and the year before?")
    still lands on the page the conversation has been using.
"""

from __future__ import annotations

QUERY_MODES = ("raw", "history", "recent", "focus")
MEMORY_MODES = ("none", "pages")
RRF_K = 60


def build_query(mode: str, earlier: list[str], question: str) -> str:
    if mode == "raw" or not earlier:
        return question
    if mode == "history":
        return " ".join([*earlier, question])
    if mode == "recent":
        return " ".join([*earlier[-2:], question])
    if mode == "focus":
        return " ".join([*earlier, question, question])
    raise ValueError(mode)


class PageMemory:
    """Decayed reciprocal-rank memory of the pages a conversation has retrieved so far."""

    def __init__(self, mode: str = "none", decay: float = 0.7, weight: float = 0.5):
        if mode not in MEMORY_MODES:
            raise ValueError(mode)
        self.mode, self.decay, self.weight = mode, decay, weight
        self.scores: dict[str, float] = {}

    def blend(self, ranking: list[str]) -> list[str]:
        """Re-rank this turn's pages using the memory, then remember this turn. Returns the new ranking."""
        if self.mode == "none":
            return ranking
        now = {p: 1.0 / (RRF_K + i + 1) for i, p in enumerate(ranking)}
        scale = 1.0 / (RRF_K + 1)  # the best possible single-turn score, to keep both parts comparable
        pages = set(now) | set(self.scores)
        fused = {p: (1 - self.weight) * now.get(p, 0.0) / scale + self.weight * self.scores.get(p, 0.0) for p in pages}
        out = sorted(fused, key=lambda p: -fused[p])
        self.scores = {p: self.decay * self.scores.get(p, 0.0) + now.get(p, 0.0) / scale for p in pages}
        return out
