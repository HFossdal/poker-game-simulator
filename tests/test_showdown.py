"""
Tests for showdown resolution and hand evaluation.
"""
import pytest
from holdem.engine.cards import Card
from holdem.engine.hand_eval import (
    best_hand, hand_category, compare_hands,
    STRAIGHT_FLUSH, FOUR_OF_A_KIND, FULL_HOUSE, FLUSH,
    STRAIGHT, THREE_OF_A_KIND, TWO_PAIR, ONE_PAIR, HIGH_CARD,
)


def cards(*s: str) -> list[Card]:
    return [Card.from_str(x) for x in s]


# ── hand category tests ───────────────────────────────────────────────────

def test_royal_flush():
    c = cards("As", "Ks", "Qs", "Js", "Ts")
    score, _ = best_hand(c)
    assert score[0] == STRAIGHT_FLUSH
    assert hand_category(score) == "Royal Flush"


def test_straight_flush():
    c = cards("9h", "8h", "7h", "6h", "5h")
    score, _ = best_hand(c)
    assert score[0] == STRAIGHT_FLUSH


def test_four_of_a_kind():
    c = cards("As", "Ah", "Ad", "Ac", "2s")
    score, _ = best_hand(c)
    assert score[0] == FOUR_OF_A_KIND


def test_full_house():
    c = cards("As", "Ah", "Ad", "Ks", "Kh")
    score, _ = best_hand(c)
    assert score[0] == FULL_HOUSE


def test_flush():
    c = cards("As", "Ks", "Qs", "Js", "9s")
    score, _ = best_hand(c)
    assert score[0] == FLUSH


def test_straight():
    c = cards("9s", "8h", "7d", "6c", "5s")
    score, _ = best_hand(c)
    assert score[0] == STRAIGHT


def test_wheel_straight():
    c = cards("As", "2h", "3d", "4c", "5s")
    score, _ = best_hand(c)
    assert score[0] == STRAIGHT
    assert score[1] == 5  # 5-high


def test_three_of_a_kind():
    c = cards("As", "Ah", "Ad", "Ks", "Qh")
    score, _ = best_hand(c)
    assert score[0] == THREE_OF_A_KIND


def test_two_pair():
    c = cards("As", "Ah", "Ks", "Kh", "Qd")
    score, _ = best_hand(c)
    assert score[0] == TWO_PAIR


def test_one_pair():
    c = cards("As", "Ah", "Ks", "Qh", "Jd")
    score, _ = best_hand(c)
    assert score[0] == ONE_PAIR


def test_high_card():
    c = cards("As", "Kh", "Qd", "Jc", "9s")
    score, _ = best_hand(c)
    assert score[0] == HIGH_CARD


# ── comparison tests ──────────────────────────────────────────────────────

def test_flush_beats_straight():
    flush    = cards("As", "Ks", "Qs", "Js", "9s")
    straight = cards("9s", "8h", "7d", "6c", "5s")
    assert compare_hands(flush, straight) == 1


def test_full_house_beats_flush():
    fh    = cards("As", "Ah", "Ad", "Ks", "Kh")
    flush = cards("As", "Ks", "Qs", "Js", "9s")
    assert compare_hands(fh, flush) == 1


def test_seven_card_best_hand():
    # Two hole + five board → should pick best 5
    hole  = cards("As", "Kd")
    board = cards("Qh", "Jc", "Ts", "2h", "3d")
    all7  = hole + board
    score, five = best_hand(all7)
    assert score[0] == STRAIGHT  # A K Q J T Broadway straight


def test_tie_returns_zero():
    hand1 = cards("As", "Kh", "Qd", "Jc", "9s")
    hand2 = cards("Ad", "Kc", "Qs", "Jh", "9d")
    assert compare_hands(hand1, hand2) == 0


def test_tiebreak_by_kicker():
    # Both have a pair of aces; seat 0 has K kicker, seat 1 has Q kicker
    hand1 = cards("As", "Ah", "Ks", "2d", "3c")
    hand2 = cards("Ad", "Ac", "Qs", "2h", "3d")
    assert compare_hands(hand1, hand2) == 1


def test_need_at_least_5_cards():
    with pytest.raises(ValueError):
        best_hand(cards("As", "Kh", "Qd", "Jc"))
