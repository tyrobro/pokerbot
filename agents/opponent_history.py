"""Cross-hand opponent memory for agents that use it (Section 4.4): kept
for one pairing (both legs), cleared by flush(). Only the most recent
HISTORY_WINDOW hands are kept: each decision converts the window to Rust,
so an unbounded history over a 2,000-hand pairing would add real cost.
The window is my choice (a performance bound), not a spec value."""

HISTORY_WINDOW = 100


def to_payload(entry) -> tuple:
    return (
        [(a.street, a.action_type, a.amount, a.pot_size_at_time) for a in entry.actions],
        bool(entry.showdown_reached),
        entry.self_won,
        int(entry.self_stack_delta),
    )


class OpponentHistoryMixin:
    def _init_history(self, window: int = HISTORY_WINDOW) -> None:
        self._history_window = window
        self._history_payload = []

    def observe_hand_result(self, entry) -> None:
        self._history_payload.append(to_payload(entry))
        extra = len(self._history_payload) - self._history_window
        if extra > 0:
            del self._history_payload[:extra]

    def flush(self) -> None:
        self._history_payload = []