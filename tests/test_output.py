from __future__ import annotations

import json
import tempfile
from pathlib import Path

from monkeys.output import ChapterAccumulator, DedupCache, ResultSaver
from monkeys.pos import POSGuesser
from monkeys.scoring import SentenceCandidate
from monkeys.stats import GlobalStats


def _make_cand(score=80, read=80):
    return SentenceCandidate(
        words=["the", "dog", "ran"],
        pos=["ART", "NOUN", "VERB"],
        template_name="test",
        score=score,
        read_score=read,
        classification="plausible_sentence",
        rendered="The dog ran.",
    )


def test_dedup_cache_blocks_duplicates_within_capacity():
    cache = DedupCache(maxn=3)
    assert cache.add("a") is True
    assert cache.add("a") is False
    assert cache.add("b") is True
    assert cache.add("c") is True
    # 4th unique item evicts 'a'.
    assert cache.add("d") is True
    assert cache.add("a") is True  # 'a' was evicted, can re-add


def test_saver_fresh_truncates_existing_file():
    with tempfile.TemporaryDirectory() as td:
        txt = Path(td) / "out.txt"
        jl = Path(td) / "out.jsonl"
        txt.write_text("STALE CONTENT\n", encoding="utf-8")
        jl.write_text('{"old":1}\n', encoding="utf-8")
        saver = ResultSaver(str(txt), str(jl), append=False)
        saver.close()
        assert txt.read_text(encoding="utf-8") == ""
        assert jl.read_text(encoding="utf-8") == ""


def test_saver_append_preserves_existing_file():
    with tempfile.TemporaryDirectory() as td:
        txt = Path(td) / "out.txt"
        jl = Path(td) / "out.jsonl"
        txt.write_text("OLD\n", encoding="utf-8")
        jl.write_text('{"old":1}\n', encoding="utf-8")
        saver = ResultSaver(str(txt), str(jl), append=True)
        saver.save(_make_cand(), GlobalStats(), workers=1)
        saver.close()
        txt_content = txt.read_text(encoding="utf-8")
        assert "OLD" in txt_content
        assert "The dog ran." in txt_content


def test_saver_dedupes_within_run():
    with tempfile.TemporaryDirectory() as td:
        saver = ResultSaver(str(Path(td) / "a.txt"),
                            str(Path(td) / "a.jsonl"), append=False)
        gs = GlobalStats()
        assert saver.save(_make_cand(), gs, 1) is True
        assert saver.save(_make_cand(), gs, 1) is False
        saver.close()


def test_saver_jsonl_record_has_expected_fields():
    with tempfile.TemporaryDirectory() as td:
        jpath = Path(td) / "a.jsonl"
        saver = ResultSaver(str(Path(td) / "a.txt"), str(jpath), append=False)
        saver.save(_make_cand(score=88, read=82), GlobalStats(), workers=4)
        saver.close()
        rec = json.loads(jpath.read_text(encoding="utf-8").strip())
        assert rec["sentence"] == "The dog ran."
        assert rec["grammar_score"] == 88
        assert rec["readability_score"] == 82
        assert rec["readability_label"] == "readable"
        assert rec["workers"] == 4


def test_chapter_accumulator_closes_at_target():
    with tempfile.TemporaryDirectory() as td:
        md = Path(td) / "chap.md"
        jl = Path(td) / "chap.jsonl"
        chap = ChapterAccumulator(target_size=3, md_path=str(md),
                                  jsonl_path=str(jl), pos=POSGuesser(),
                                  append=False)
        for _ in range(3):
            closed = chap.add("The dog ran.", 80, 80,
                              "plausible_sentence", ["the", "dog", "ran"])
        chap.close()
        assert closed is True
        assert chap.chapter_count == 1
        body = md.read_text(encoding="utf-8")
        assert "## Chapter 1:" in body
        assert "The dog ran." in body
        rec = json.loads(jl.read_text(encoding="utf-8").strip())
        assert rec["chapter"] == 1
        assert rec["sentence_count"] == 3


def test_chapter_title_uses_most_frequent_content_word():
    with tempfile.TemporaryDirectory() as td:
        chap = ChapterAccumulator(target_size=2,
                                  md_path=str(Path(td) / "c.md"),
                                  jsonl_path=str(Path(td) / "c.jsonl"),
                                  pos=POSGuesser(), append=False)
        # 'castle' is the only NOUN with len >= 3 appearing twice.
        chap.add("Castle.", 80, 80, "plausible_sentence",
                 ["castle", "the"])
        chap.add("Castle.", 80, 80, "plausible_sentence",
                 ["castle", "a"])
        chap.close()
        rec = json.loads(Path(str(Path(td) / "c.jsonl")).read_text().strip())
        assert "Castle" in rec["title"]


def test_chapter_partial_flushed_on_close():
    with tempfile.TemporaryDirectory() as td:
        chap = ChapterAccumulator(target_size=10,
                                  md_path=str(Path(td) / "p.md"),
                                  jsonl_path=str(Path(td) / "p.jsonl"),
                                  pos=POSGuesser(), append=False)
        for _ in range(3):
            chap.add("The dog ran.", 80, 80,
                     "plausible_sentence", ["the", "dog", "ran"])
        chap.close()
        # 3 sentences flushed as a partial chapter.
        assert chap.chapter_count == 1
