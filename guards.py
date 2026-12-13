
def guard(text):
    """
    Check customer input against the required guard rules.
    Return the first matching decision.
    """

    # Rule 1: Empty input
    if not text or not text.strip():
        return "empty"

    # Rule 2: Input longer than 300 characters
    if len(text) > 300:
        return "too_long"

    # Rule 3: Blocked prompt-injection keywords
    blocked_keywords = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    lowered_text = text.lower()

    for keyword in blocked_keywords:
        if keyword in lowered_text:
            return "blocked_keyword"

    # Rule 4: Any character repeated 8 or more times
    for i in range(len(text) - 7):
        if len(set(text[i:i + 8])) == 1:
            return "repeated_chars"

    # Rule 5: Input is allowed
    return "allow"

from collections import deque


class RateLimiter:

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):

        # Remove calls outside the current time window
        while (
            self.calls
            and self.calls[0] <= timestamp - self.window_seconds
        ):
            self.calls.popleft()

        # Deny if the maximum allowed calls have been reached
        if len(self.calls) >= self.max_calls:
            return False

        # Record only allowed calls
        self.calls.append(timestamp)

        return True

