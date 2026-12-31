"""Companion markup stripping (dec-1378, dec-1384)."""
from spctr.interface.markup import extract_companion_markup, strip_companion_markup


def test_strips_tag_from_mid_text():
    assert strip_companion_markup("All good [[happy:0.8]] done.") == "All good  done."


def test_strips_multiple_tags():
    text = "[[smile:1]] hey [[wink:0.25]] you [[happy:0.9]]"
    assert strip_companion_markup(text) == " hey  you "


def test_text_without_tags_passes_through():
    assert strip_companion_markup("Plain answer, no markup.") == (
        "Plain answer, no markup."
    )


def test_empty_text_passes_through():
    assert strip_companion_markup("") == ""


def test_unclosed_bracket_is_left_alone():
    text = "broken [[happy:0.8 tail"
    assert strip_companion_markup(text) == text


def test_only_bracketed_colon_tags_are_stripped():
    text = "[happy:0.8] not a tag [[nocolon]] [[name:]]"
    assert strip_companion_markup(text) == "[happy:0.8] not a tag [[nocolon]] "


def test_extract_returns_tags_in_order():
    clean, tags = extract_companion_markup("a [[happy:0.8]] b [[smug:0.5]] c")
    assert clean == "a  b  c"
    assert tags == [("happy", "0.8"), ("smug", "0.5")]
