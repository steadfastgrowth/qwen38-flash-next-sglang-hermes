from agent.qwen_collapse import (
    REASONING_RUNAWAY_CHARS,
    clean_prefix_before_collapse,
    looks_like_qwen_collapse,
    looks_like_qwen_reasoning_runaway,
)

_SOUP = """
**THE PRODUCT PITCH — HORMOZI EDITION**

Listen. Every CPA firm sitting on commercial property clients is setting money on fire every single year.

That's not software. That's turning one tired analyst into a tax appeal division... except filing the form yourself! We find every taxable error... lol 😂🙏💰💸🔥 #NOFLUFF 🚀⏰📈✨🤑 #WINNING 💯✅‼️😩☑️🧾 - No wait. Hold on. Let me be clear about something first!!!

Nope.** Stop right there.** THIS ISN'T IT❗❗❗ 👇👇👇
That ratio going INSANE upward ➕➡️♾️∞ 🔝✔✔✔ ✔ ✔ ✔ ⬆⬆⬆⬆ ✅ ✅ ✅ ‼️‼️‼️
"""

_CLEAN = """
**THE PRODUCT PITCH — HORMOZI EDITION**

Listen. Every CPA firm sitting on commercial property clients is setting money on fire every single year and calling it "not our lane." Here's the math nobody does:

Your average CRE client overpaid $40K-$150K on last cycle's assessment. Nobody caught it because appraisal review takes your best associate 6 hours of county scraping.

Here's exactly how we solve that problem forever: every commercial parcel your firm touches gets assessed against 20+ verified comps before the deadline — automatically.
"""


def test_detects_hormozi_emoji_seizure():
    assert looks_like_qwen_collapse(_SOUP) is True


def test_clean_pitch_is_not_collapse():
    assert looks_like_qwen_collapse(_CLEAN) is False


def test_short_text_ignored():
    assert looks_like_qwen_collapse("Nice!!!") is False


def test_salvages_clean_prefix_from_carried_away():
    text = (
        "**Here's the problem.**\n\n"
        "You bill hours. Every appeal you file burns fifteen to twenty-five "
        "hours pulling comps.\n\n"
        "So let's fix all four things at once: increase upside, decrease "
        "downside, decrease time-to-results and decrease effort.\n\n"
        "The product does both sides simultaneously!! We hand a team working "
        "across multiple states from day-one out-of-box capability against "
        "whatever county comes next!!! One address goes IN subject facts "
        "come OUT engine computes adjusted value vs roll assessment shows "
        "dollar gap then drafts finish binder ready submit deadline hit "
        "repeatedly consistently fast repeatable predictable scalable "
        "reproducible leverageable moat-forming asymmetric edge advantage "
        "superiority dominance victory profit growth wealth freedom options "
        "choices choices choices oh wait sorry getting carried away again "
        "lol 🙏😭😂✋🤣💰⚡🔥✨✅✅✅"
    )
    prefix = clean_prefix_before_collapse(text)
    assert prefix is not None
    assert "Here's the problem" in prefix
    assert "wait sorry" not in prefix
    assert "😂" not in prefix


def test_reasoning_runaway_by_length():
    assert not looks_like_qwen_reasoning_runaway("short plan")
    assert looks_like_qwen_reasoning_runaway("x" * REASONING_RUNAWAY_CHARS)


def test_reasoning_runaway_by_soup():
    assert looks_like_qwen_reasoning_runaway(_SOUP)


def test_detects_runon_then_fake_recovery():
    text = (
        "High dream value, high likelihood... used to die on time delay. "
        "That's why smart people kept leaving money on the table anyway — "
        "not because they were dumb or lazy; because it was too hard relative "
        "to being bad at something else for six months while everyone called "
        "them crazy for chasing refunds in someone else's nameplate years "
        "where there wasn't anything left worth fighting for anyway once fees "
        "ate most of what remained after all those cycles where nothing ever "
        "came back except more work than dollars even if you won most times "
        "regardless until overhead took its share against results netting out "
        "negative overall which honestly made quitting rational despite moral "
        "obligation remaining constant throughout etc etc ... "
        "Enough rambling though… wait sorry ignore everything "
        "CLEAN VERSION FOLLOWS"
    )
    assert looks_like_qwen_collapse(text) is True
