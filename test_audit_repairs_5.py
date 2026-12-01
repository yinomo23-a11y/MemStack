"""Offline regression tests for v3.2.1/v3.3.0 recall packing, update hints, BM25, and concurrency."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import time
import unittest


class AuditRepairs5Test(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="memstack_v321_")
        self.root = Path(self._tmp.name)
        self._prev_env = os.environ.get("MEMORY_DATA_DIR")
        os.environ["MEMORY_DATA_DIR"] = str(self.root)
        import config
        self._saved_cfg = {
            k: getattr(config, k)
            for k in (
                "BASE_DIR", "WORKING_MEM_PATH", "LONG_TERM_ACTIVE_PATH",
                "LONG_TERM_COLD_PATH", "SHORT_TERM_PATH", "LOCK_FILE_PATH",
                "MOOD_FILE_PATH", "ROLE_FILE_PATH",
            )
            if hasattr(config, k)
        }
        config.BASE_DIR = str(self.root)
        config.WORKING_MEM_PATH = str(self.root / "working_mem.json")
        config.LONG_TERM_ACTIVE_PATH = str(self.root / "active.json")
        config.LONG_TERM_COLD_PATH = str(self.root / "cold.json")
        config.SHORT_TERM_PATH = str(self.root / "shortterm.json")
        config.LOCK_FILE_PATH = str(self.root / "memory_data.lock")
        config.MOOD_FILE_PATH = str(self.root / "mood_state.json")
        config.ROLE_FILE_PATH = str(self.root / "role.md")
        import memory_manager
        import daily_consolidation
        import session_init
        import window_recall
        for mod in (memory_manager, daily_consolidation, session_init):
            for attr, val in (
                ("WORKING_MEM_PATH", config.WORKING_MEM_PATH),
                ("LONG_TERM_ACTIVE_PATH", config.LONG_TERM_ACTIVE_PATH),
                ("LONG_TERM_COLD_PATH", config.LONG_TERM_COLD_PATH),
                ("SHORT_TERM_PATH", config.SHORT_TERM_PATH),
                ("LOCK_FILE_PATH", config.LOCK_FILE_PATH),
                ("MOOD_FILE_PATH", config.MOOD_FILE_PATH),
                ("ROLE_FILE_PATH", config.ROLE_FILE_PATH),
            ):
                if hasattr(mod, attr):
                    setattr(mod, attr, val)
        window_recall.BASE_DIR = str(self.root)
        window_recall.WINDOW_EMBED_CACHE = str(self.root / "state" / "window_embed_cache.json")

    def tearDown(self):
        import config
        for k, v in self._saved_cfg.items():
            setattr(config, k, v)
        if self._prev_env is None:
            os.environ.pop("MEMORY_DATA_DIR", None)
        else:
            os.environ["MEMORY_DATA_DIR"] = self._prev_env
        self._tmp.cleanup()

    def test_consolidation_does_not_swallow_numeric_or_update_changes(self):
        import daily_consolidation
        from schema import MemoryItem

        same_vec = [1.0, 0.0, 0.0, 0.0]
        old = MemoryItem("I go to the gym 3 times a week.", mem_type="long_term", session_id="s1")
        old.embedding = list(same_vec)
        upd_num = MemoryItem("I go to the gym 5 times a week.", mem_type="working", session_id="s1")
        upd_num.embedding = list(same_vec)
        upd_neg = MemoryItem("I no longer go to the gym 3 times a week.", mem_type="working", session_id="s1")
        upd_neg.embedding = list(same_vec)
        upd_cue = MemoryItem("I moved to Seattle recently.", mem_type="working", session_id="s1")
        upd_cue.embedding = list(same_vec)
        dup_same = MemoryItem("I go to the gym 3 times a week.", mem_type="working", session_id="s1")
        dup_same.embedding = list(same_vec)

        self.assertEqual(daily_consolidation._find_duplicate(upd_num, [old]), -1)
        self.assertEqual(daily_consolidation._find_duplicate(upd_neg, [old]), -1)
        self.assertEqual(daily_consolidation._find_duplicate(upd_cue, [old]), -1)
        self.assertEqual(daily_consolidation._find_duplicate(dup_same, [old]), 0)

    def test_render_excerpts_long_and_multi_session_records_within_budget(self):
        import config
        from memory_manager import MemoryManager
        from services.memory_tools import mcp_add
        from services.recall_service import recall_core, render_for_prompt

        vec = [1.0, 0.0, 0.0, 0.0]
        mgr = MemoryManager(embedding_func=lambda _: vec)
        long_note = ("Background filler text without target details. " * 75) + "The quarterly review is at Pine Hall."
        self.assertGreater(len(long_note), config.RECALL_MAX_CHARS)
        mcp_add(mgr, {"session_id": "s1", "content": long_note, "is_manual": True})
        core = recall_core(mgr, "Where is the quarterly review?", embedding_func=lambda _: vec, session_id="s1")
        rendered = render_for_prompt(core)
        self.assertEqual(len(rendered["items"]), 1)
        self.assertLessEqual(rendered["chars"], config.RECALL_MAX_CHARS)
        self.assertIn("Pine Hall", rendered["text"])
        self.assertTrue(rendered["items"][0].get("truncated"))

    def test_zero_vector_correction_remains_recallable_and_non_fatal(self):
        from memory_manager import MemoryManager
        from services.memory_tools import mcp_add
        from services.correction_service import correct
        from services.recall_service import recall_core, render_for_prompt

        vec = [1.0, 0.0, 0.0, 0.0]
        good = MemoryManager(embedding_func=lambda _: vec)
        a1 = mcp_add(good, {"session_id": "s1", "content": "Office is in North Building 204.", "is_manual": True})
        a2 = mcp_add(good, {"session_id": "s1", "content": "Budget workshop is Monday.", "is_manual": True})
        self.assertTrue(a1["vector_ready"] and a2["vector_ready"])

        bad = MemoryManager(embedding_func=lambda _: [0.0, 0.0, 0.0, 0.0])
        corr = correct(bad, a1["mem_id"], "Office moved to South Building 508.",
                       operation_id="corr-z", reason="moved", session_id="s1")
        self.assertTrue(corr["written"])
        self.assertFalse(corr["vector_ready"])

        rec = MemoryManager(embedding_func=lambda _: vec)
        core = recall_core(rec, "South Building 508", embedding_func=lambda _: vec, session_id="s1")
        shown = render_for_prompt(core)
        ids = [i["id"] for i in shown["items"]]
        self.assertIn(corr["mem_id"], ids)
        self.assertNotIn(a1["mem_id"], ids)
        self.assertFalse(core["degraded"])
        self.assertTrue(core.get("warnings"))

    def test_embedding_computed_outside_global_lock(self):
        from memory_manager import MemoryManager
        from services.memory_tools import add_active
        from services.recall_service import recall_core

        entered, resume = Event(), Event()
        vec = [1.0, 0.0, 0.0, 0.0]

        def slow_embed(_text):
            entered.set()
            assert resume.wait(5)
            return vec

        writer = MemoryManager(embedding_func=slow_embed)
        reader = MemoryManager()
        with ThreadPoolExecutor(max_workers=2) as pool:
            write_fut = pool.submit(add_active, writer, "Team lunch is Thursday.", "s1", {"source": "manual_remember"})
            self.assertTrue(entered.wait(2))
            t0 = time.perf_counter()
            read_fut = pool.submit(recall_core, reader, "Team lunch", embedding_func=lambda _: vec, session_id="s1")
            res = read_fut.result(timeout=0.5)
            elapsed = time.perf_counter() - t0
            resume.set()
            self.assertTrue(write_fut.result(3)["written"])
            self.assertFalse(res.get("degraded"))
            self.assertLess(elapsed, 0.5)

    def test_corrupt_mood_file_degrades_gracefully(self):
        import config
        from session_init import get_mood_line

        Path(config.MOOD_FILE_PATH).write_text('{"moods":', encoding="ascii")
        line = get_mood_line()
        self.assertIn("平静", line)

    def test_recall_core_honors_explicit_top_k(self):
        from memory_manager import MemoryManager
        from schema import MemoryItem
        from services.recall_service import recall_core

        vec = [1.0, 0.0, 0.0, 0.0]
        mgr = MemoryManager(embedding_func=lambda _: vec)
        mgr.active_mems = []
        for i in range(10):
            m = MemoryItem(f"Milestone report item {i}", mem_type="long_term", session_id="s1")
            m.mem_id = f"m-{i}"
            m.embedding = list(vec)
            mgr.active_mems.append(m)
        c5 = recall_core(mgr, "Milestone report", embedding_func=lambda _: vec, session_id="s1")
        c10 = recall_core(mgr, "Milestone report", embedding_func=lambda _: vec, top_k=10, session_id="s1")
        self.assertEqual(len(c5["results"]), 5)
        self.assertEqual(len(c10["results"]), 10)

    def test_batch_cosine_handles_inplace_embedding_mutation(self):
        import recall_engine
        from schema import MemoryItem

        mems = [MemoryItem(f"doc {i}") for i in range(20)]
        for m in mems:
            m.embedding = [1.0, 0.0, 0.0, 0.0]
        s1 = recall_engine._batch_cosine_similarities([1.0, 0.0, 0.0, 0.0], mems)
        for m in mems:
            m.embedding[:] = [0.0, 1.0, 0.0, 0.0]
        s2 = recall_engine._batch_cosine_similarities([1.0, 0.0, 0.0, 0.0], mems)
        self.assertAlmostEqual(s1[0], 1.0, places=4)
        self.assertAlmostEqual(s2[0], 0.0, places=4)

    def test_window_recall_reuses_query_embedding(self):
        from memory_manager import MemoryManager
        from services.recall_service import recall_core

        win_dir = self.root / "window" / "s1"
        win_dir.mkdir(parents=True, exist_ok=True)
        turn = {"said_at": time.time(), "his": "Going for a park walk", "said": "Sounds nice", "source": "prod", "turn": 1}
        (win_dir / "turns.jsonl").write_text(json.dumps(turn) + "\n", encoding="utf-8")

        calls = []
        def count_embed(text):
            calls.append(text)
            return [1.0, 0.0, 0.0, 0.0]

        mgr = MemoryManager(embedding_func=count_embed)
        recall_core(mgr, "park walk", embedding_func=count_embed, session_id="s1")
        self.assertEqual(sum(1 for t in calls if t == "park walk"), 1)

    def test_conflict_update_tags_older_record_and_ranks_newer_first(self):
        from memory_manager import MemoryManager
        from services.memory_tools import mcp_add
        from services.recall_service import recall_core, render_for_prompt

        old_vec = [1.0, 0.0, 0.0, 0.0]
        new_vec = [0.856, 0.517, 0.0, 0.0]

        def embed(text):
            return new_vec if "45" in text else old_vec

        mgr = MemoryManager(embedding_func=embed)
        r_old = mcp_add(mgr, {"session_id": "s1", "content": "My commute takes 25 minutes by bus.", "is_manual": True})
        r_new = mcp_add(mgr, {"session_id": "s1", "content": "My commute now takes 45 minutes by train.", "is_manual": True})

        old_mem = next(m for m in mgr.active_mems if m.mem_id == r_old["mem_id"])
        self.assertEqual(old_mem.superseded_hint_by, r_new["mem_id"])

        core = recall_core(mgr, "How long is my commute?", embedding_func=lambda _: old_vec, session_id="s1")
        ids = [m.mem_id for m, _ in core["results"]]
        self.assertEqual(ids[0], r_new["mem_id"])
        self.assertIn(r_old["mem_id"], ids)
        rendered = render_for_prompt(core)
        self.assertIn("已有较新相关记录", rendered["text"])
        self.assertRegex(rendered["text"], r"\d{4}-\d{2}-\d{2}")

    def test_rel_time_always_includes_exact_iso_date(self):
        import datetime
        from services.recall_service import _rel_time

        now_dt = datetime.datetime(2026, 12, 1, 15, 30)
        now_ts = now_dt.timestamp()
        for delta_days in (0, 1, 2, 5, 30, 120, 400):
            target_dt = now_dt - datetime.timedelta(days=delta_days)
            out = _rel_time(target_dt.timestamp(), now_ts)
            self.assertIn(target_dt.strftime("%Y-%m-%d"), out)

    def test_bm25_lexical_bonus_breaks_ties_and_respects_semantic_gate(self):
        from recall_engine import hybrid_rerank
        from schema import MemoryItem

        q_vec = [1.0, 0.0, 0.0, 0.0]
        mems = []
        for i in range(19):
            m = MemoryItem(f"Routine grocery shopping note number {i}.", mem_type="long_term", session_id="s1")
            m.mem_id = f"fill-{i}"
            m.embedding = list(q_vec)
            mems.append(m)
        target = MemoryItem("Bought a fresh CinnamonRoll77 pastry at the bakery.", mem_type="long_term", session_id="s1")
        target.mem_id = "target-bm25"
        target.embedding = list(q_vec)
        mems.append(target)

        low_sim = MemoryItem("Unrelated CinnamonRoll77 low similarity entry.", mem_type="long_term", session_id="s1")
        low_sim.mem_id = "low-sim"
        low_sim.embedding = [0.2, 0.9798, 0.0, 0.0]
        mems.append(low_sim)

        ranked = hybrid_rerank(
            q_vec, [], {"valence": "neutral", "intensity": 0.0}, mems,
            top_k=5, update_strength=False,
            query_text="Where did I buy CinnamonRoll77?", min_similarity=0.45,
        )
        self.assertEqual(ranked[0][0].mem_id, "target-bm25")
        self.assertNotIn("low-sim", [m.mem_id for m, _ in ranked])

    def test_broad_recall_query_expands_default_top_k_only_when_unspecified(self):
        import config
        from memory_manager import MemoryManager
        from recall_engine import is_broad_recall_query
        from schema import MemoryItem
        from services.recall_service import recall_core

        self.assertTrue(is_broad_recall_query("How many books did I finish in total?"))
        self.assertTrue(is_broad_recall_query("汇总一下我做过哪些项目"))
        self.assertFalse(is_broad_recall_query("What is the office Wi-Fi password?"))

        vec = [1.0, 0.0, 0.0, 0.0]
        mgr = MemoryManager(embedding_func=lambda _: vec)
        mgr.active_mems = []
        for i in range(12):
            m = MemoryItem(f"Completed project milestone {i}.", mem_type="long_term", session_id="s1")
            m.mem_id = f"proj-{i}"
            m.embedding = list(vec)
            mgr.active_mems.append(m)

        narrow = recall_core(mgr, "project milestone", embedding_func=lambda _: vec, session_id="s1")
        broad = recall_core(mgr, "How many project milestones in total?", embedding_func=lambda _: vec, session_id="s1")
        explicit = recall_core(mgr, "How many project milestones in total?", embedding_func=lambda _: vec, top_k=3, session_id="s1")
        self.assertEqual(len(narrow["results"]), config.RECALL_TOP_K)
        self.assertEqual(len(broad["results"]), config.RECALL_BROAD_TOP_K)
        self.assertEqual(len(explicit["results"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
