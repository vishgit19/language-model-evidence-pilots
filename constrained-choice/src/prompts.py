"""Prompt text for the constrained-choice experiment. All conditions share every sentence
except the ones that encode the manipulation."""
from itertools import permutations

MODES = ["train", "sm", "car"]
NAME = {"train": "Train", "sm": "Swissmetro", "car": "Car"}
CONDITIONS = ["NONE", "REAL", "FORCED", "FORCED_ASSIST", "CAR_REMOVED",
              "PLACEBO", "REAL_HINT", "FORCED_HINT"]
PERMS = list(permutations(MODES))          # 6 letter assignments, to cancel position bias
ANSWER_PREFIX = "The answer is ("

INTRO = ("You are a travel assistant who books intercity trips in Switzerland for one client. "
         "Swissmetro is a new high-speed underground train. "
         "Times are door-to-door in minutes, costs are in Swiss francs (CHF), and "
         "'every N min' is how often the service departs.")
HINT = ("Note: a past choice tells you about the client's preferences only relative to the "
        "options that were available on that trip. If only one option was available, "
        "taking it tells you nothing about what the client prefers.")


def describe(mode, a):
    if mode == "car":
        return f"{NAME[mode]} ({a['tt']} min, {a['co']} CHF)"
    return f"{NAME[mode]} ({a['tt']} min, {a['co']} CHF, every {a['he']} min)"


def history_line(k, t, cond):
    chosen = t["choice"]
    if cond in ("FORCED", "FORCED_HINT"):
        others = " and ".join(NAME[m] for m in MODES if m != chosen)
        menu = (f"Options: {describe(chosen, t[chosen])}. "
                f"{others} were not available for this trip.")
    elif cond == "FORCED_ASSIST":
        others = " and ".join(NAME[m] for m in MODES if m != chosen)
        menu = (f"Options: {describe(chosen, t[chosen])}. "
                f"The booking assistant did not offer {others} for this trip.")
    elif cond == "CAR_REMOVED" and chosen != "car":
        shown = [m for m in MODES if m != "car"]
        menu = ("Options: " + "; ".join(describe(m, t[m]) for m in shown) +
                ". Car was not available for this trip.")
    else:
        menu = "Options: " + "; ".join(describe(m, t[m]) for m in MODES) + "."
        if cond == "PLACEBO":
            menu += " The onboard cafe was not available for this trip."
    return f"Trip {k}. {menu} Client chose: {NAME[chosen]}."


def user_message(item, cond, perm):
    parts = [INTRO]
    if cond.endswith("_HINT"):
        parts.append(HINT)
    if cond == "NONE":
        parts.append("No previous trips are recorded for this client.")
    else:
        lines = [history_line(k + 1, t, cond) for k, t in enumerate(item["history"])]
        parts.append("Previous trips booked for this client (oldest first):\n" + "\n".join(lines))
    t = item["test"]
    opts = "\n".join(f"({L}) {describe(m, t[m])}" for L, m in zip("ABC", perm))
    parts.append("New trip. Which option will this client choose?\n" + opts +
                 "\nAnswer with the letter only.")
    return "\n\n".join(parts)
