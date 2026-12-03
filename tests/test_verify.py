"""Tests for the verification pass (notebook 07)."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rater  # noqa: E402


def test_parse_verification_forms():
    assert rater.parse_verification("ITEM: 4\nQUOTE: Lead client discussions on requirements.") == (4, "Lead client discussions on requirements.")
    assert rater.parse_verification('ITEM: 1\nQUOTE: "You will own the release process."') == (1, "You will own the release process.")
    assert rater.parse_verification("ITEM: NONE\nQUOTE: NONE") == (0, None)
    assert rater.parse_verification("ITEM: 2\nQUOTE: NONE") == (2, None)
    assert rater.parse_verification("YES") == (None, None)


def test_quote_in_text_tolerates_small_slips():
    text = "Title: x\n\nAdvertisement: You will lead client discussions, mapping business requirements to the platform. Java required."
    assert rater.quote_in_text("lead client discussions, mapping business requirements to the platform", text)
    assert rater.quote_in_text("You will lead client discussions mapping business requirement to the platform", text)
    assert not rater.quote_in_text("mentor and coach junior engineers across the team", text)
    assert not rater.quote_in_text("", text)


def test_verify_request_has_its_own_system_and_form():
    kw = rater.verify_request_kwargs("claude-sonnet-5-5", "Junior Developer", "You will lead the migration.")
    assert kw["system"] == rater.VERIFY_SYSTEM
    assert kw["max_tokens"] == rater.VERIFY_MAX_TOKENS
    body = kw["messages"][0]["content"]
    assert "ITEM: <1-6 or NONE>" in body and "Junior Developer" in body and rater.RULES in body


def test_verify_pass_and_verified_labels(tmp_path):
    ads = pd.DataFrame({
        "ad_id": ["a1", "a2", "a3"], "year": [2024] * 3, "source": ["LinkedIn"] * 3,
        "title": ["Junior Developer"] * 3,
        "desc": ["You will lead the migration of the billing platform. Java required.",
                 "Design, develop, test and maintain web applications. Python required.",
                 "Write unit tests for the payments team. SQL required."],
    })
    cache = rater.RatingCache(tmp_path / "cache.jsonl")
    client = rater.FakeClient()
    # the rater's final labels: a1 YES, a2 YES (a lifecycle-list false positive), a3 NO
    fin = ads[["ad_id", "year", "source", "title"]].copy()
    fin["final"] = [1, 1, 0]
    n = rater.verify_pass(client, ads, cache, model="fake", only_ad_ids=fin[fin.final == 1].ad_id)
    assert n == 2
    assert rater.verify_pass(client, ads, cache, model="fake", only_ad_ids=fin[fin.final == 1].ad_id) == 0  # cached
    out = rater.verified_labels(fin, cache, model="fake")
    assert out.set_index("ad_id").final_verified.to_dict()["a1"] == 1
    assert out.set_index("ad_id").final_verified.to_dict()["a3"] == 0
    assert out.set_index("ad_id").quote.to_dict()["a1"].startswith("You will lead")
    assert out.set_index("ad_id").quote_found.to_dict()["a1"] is True or out.set_index("ad_id").quote_found.to_dict()["a1"] == True  # noqa: E712
    f = cache.frame("fake", rater.VERIFY_VERSION)
    assert set(f.columns) >= {"item", "quote", "quote_found"} and len(f) == 2


def test_verified_labels_without_any_verification_rows(tmp_path):
    cache = rater.RatingCache(tmp_path / "cache.jsonl")
    fin = pd.DataFrame({"ad_id": ["a1", "a2"], "year": [2024, 2024], "source": ["LinkedIn"] * 2,
                        "title": ["x", "y"], "final": [1, 0]})
    out = rater.verified_labels(fin, cache, model="fake")
    assert pd.isna(out.final_verified.iloc[0]) and out.final_verified.iloc[1] == 0
