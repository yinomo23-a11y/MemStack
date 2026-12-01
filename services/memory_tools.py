import json
import time

from services.evidence_semantics import timestamp
from services.recall_policy import RecallContext, eligible, prefer_incoming_revision, select


def window(start, end):
    start, end = timestamp(start), timestamp(end)
    if start is not None and end is not None and start >= end:
        raise ValueError("effective_from must precede effective_to")
    return start, end


def add_active(manager, content, session_id, options, operation_id=None, fingerprint=None, _precomputed_embedding=None):
    from atomic_io import atomic_write_json
    from schema import MemoryItem
    from services.deletion_service import excluded
    from services.evidence_semantics import valid_vector
    from services.write_receipts import previous, record

    if not str(content or "").strip():
        return None
    fields = dict(options)
    fields.pop("mem_type", None)
    fields.setdefault("source", "auto")
    start, end = window(fields.pop("effective_from", None), fields.pop("effective_to", None))
    payload = fingerprint if fingerprint is not None else content
    path = manager._pool_path("active")
    # Compute embedding outside the global file lock to avoid blocking concurrent reads.
    emb = _precomputed_embedding
    if emb is None and manager.embedding_func:
        emb = manager.embedding_func(content)
    with manager.lock:
        if excluded(dict(fields, content=content, session_id=session_id)):
            raise ValueError("source_deleted")
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            data = {"memories": []}
        prior = previous(data, operation_id, payload)
        if prior is not None:
            return prior
        item = MemoryItem(content, mem_type="long_term", session_id=session_id, **fields)
        item.effective_from, item.effective_to = start, end
        if emb is not None:
            item.embedding = emb
        vec_ready = valid_vector(item.embedding)
        item.strength = max(item.strength, 70.0)
        item.consolidation_level = 3
        if vec_ready and data.get("memories"):
            from daily_consolidation import is_factual_divergence
            from recall_engine import cosine_similarity
            from config import DEDUPLICATION_SIM_THRESHOLD
            new_priv = bool(getattr(item, "is_private", False))
            for old_row in data["memories"]:
                if not isinstance(old_row, dict) or old_row.get("corrected_by") or old_row.get("status") == "superseded":
                    continue
                if old_row.get("mem_type") in ("episode", "superseded", "unavailable", "lesson", "reflection"):
                    continue
                if bool(old_row.get("is_private", False)) != new_priv:
                    continue
                old_sid = str(old_row.get("session_id") or "")
                if (str(session_id or "").startswith("group:") or old_sid.startswith("group:")) and old_sid != str(session_id or ""):
                    continue
                old_emb = old_row.get("embedding")
                if valid_vector(old_emb, len(item.embedding)):
                    if cosine_similarity(item.embedding, old_emb) >= DEDUPLICATION_SIM_THRESHOLD and is_factual_divergence(item.content, old_row.get("content", "")):
                        old_row["superseded_hint_by"] = item.mem_id
                        for cached in manager.active_mems:
                            if cached.mem_id == old_row.get("mem_id"):
                                cached.superseded_hint_by = item.mem_id
        data.setdefault("memories", []).append(item.to_dict())
        result = {"written": True, "mem_id": item.mem_id, "pool": "active", "vector_ready": vec_ready}
        record(data, operation_id, payload, result)
        atomic_write_json(path, data)
        manager.active_mems.append(item)
        return result


def mcp_add(manager, args):
    from config import WORKING_MEM_PATH
    from services.write_receipts import previous

    session_id, content = args.get("session_id"), args.get("content")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id is required")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("content is required")
    manual, tags = args.get("is_manual", False), args.get("tags", [])
    if not isinstance(manual, bool) or not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
        raise ValueError("invalid is_manual or tags")
    start, end = window(args.get("effective_from"), args.get("effective_to"))
    operation_id = args.get("operation_id")
    if operation_id is not None and (not isinstance(operation_id, str) or not operation_id.strip() or len(operation_id) > 128):
        raise ValueError("invalid operation_id")
    if operation_id is not None:
        operation_id = "mcp-add:" + operation_id
    fields = {"tags": tags, "chunk_priority": 10 if manual else 5,
              "source": "manual_remember" if manual else "auto"}
    durable = manual or start is not None or end is not None
    if durable:
        fields.update(effective_from=start, effective_to=end)
    payload = json.dumps([session_id, content, manual, tags, start, end], ensure_ascii=False)
    pre_emb = manager.embedding_func(content) if manager.embedding_func else None
    with manager.lock:
        if operation_id:
            other_pool = WORKING_MEM_PATH if durable else manager._pool_path("active")
            try:
                with open(other_pool, encoding="utf-8") as f:
                    prior = previous(json.load(f), operation_id, payload)
            except FileNotFoundError:
                prior = None
            if prior is not None:
                return prior
        if durable:
            return add_active(manager, content, session_id, fields, operation_id, payload,
                              _precomputed_embedding=pre_emb)
        return manager.add_working_memory(session_id, content, **fields,
                                          operation_id=operation_id, receipt_payload=payload,
                                          _precomputed_embedding=pre_emb)


def cold_search(manager, args, embedding_func):
    from daily_consolidation import awaken_cold_memory
    from recall_engine import recall_cold
    from services.evidence_store import load
    from services.evidence_semantics import labels, supports
    from slot_check import find_slot

    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query is required")
    session_id = args.get("session_id", "")
    top_k, awake = args.get("top_k", 3), args.get("awake", False)
    if not isinstance(session_id, str) or type(top_k) is not int or not 1 <= top_k <= 10 or not isinstance(awake, bool):
        raise ValueError("invalid session_id, top_k or awake")
    context = RecallContext(query, session_id, as_of=args.get("as_of"))
    if awake and (not session_id or context.as_of is not None):
        raise ValueError("awakening requires a current session")
    with manager.lock:
        archived = manager._load_cold_mems()
        active = manager._load_active_mems()
        shortterm = manager._load_shortterm_mems()
        sources = load()
        canonical_pool = {}
        for pool_name, pool_items in (('cold', archived), ('shortterm', shortterm),
                                      ('active', active)):
            for m in pool_items:
                mid = str(m.mem_id)
                if mid not in canonical_pool or prefer_incoming_revision(sources[mid], m):
                    sources[mid] = m
                    canonical_pool[mid] = pool_name
        for r in getattr(manager, '_non_recall_rows', []) or []:
            if isinstance(r, dict) and r.get('mem_id') and r.get('mem_type') in ('superseded', 'unavailable'):
                mid = str(r['mem_id'])
                sources[mid] = r
                canonical_pool[mid] = 'active'
        candidates = select(archived, context, pool="cold", sources=sources)
        candidates = [
            m for m in candidates
            if canonical_pool.get(str(m.mem_id)) == 'cold'
            or eligible(sources[str(m.mem_id)], context,
                        pool=canonical_pool[str(m.mem_id)], sources=sources)
        ]
        if find_slot(query)[0]:
            candidates = [m for m in candidates if supports(vars(m), query)]
        if awake:
            candidates = [m for m in candidates if not m.session_id or m.session_id == session_id]
        active_ids = {m.mem_id for m in active}
    hits = recall_cold(embedding_func(query), candidates, top_k=top_k,
                       query_text=query, exclude_ids=active_ids if not awake else None)
    items = []
    for item, score in hits:
        if awake:
            try:
                awaken_cold_memory(item.mem_id, context=context)
            except (KeyError, ValueError):
                continue
        items.append({"mem_id": item.mem_id, "content": item.content[:280],
                      "score": score, "qualification": labels(vars(item)),
                      "pool": "active" if awake else "cold"})
    return {"items": items}


def limit_text(text, limit=4096):
    if len(text) <= limit:
        return text
    if limit != 4096:
        return text[:limit - 1] + "…"
    omitted = len(text) - 2560
    return text[:2048] + f"\n[…已截断 {omitted} 字符…]\n" + text[-512:]


def supplemental_matches(view, context, sources, query_vector):
    import re
    from difflib import SequenceMatcher
    from config import WORKING_MEM_PATH, WORKING_MEM_DEFAULT_TTL
    from schema import MemoryItem
    from services.evidence_semantics import valid_vector

    query = re.sub(r"[^\w]+", " ", context.query.casefold()).strip()[:400]
    use_lexical = not valid_vector(query_vector)
    active = [m for m in view.active_mems
              if (m.source in ("manual_remember", "owner_correction")
                  or getattr(m, "content_source", "") == "explicit_correction")
              and (use_lexical or not valid_vector(m.embedding))]
    shortterm = [m for m in view.shortterm_mems if use_lexical or not valid_vector(m.embedding)]
    work = []
    if context.session_id and context.as_of is None:
        try:
            with open(WORKING_MEM_PATH, encoding="utf-8") as f:
                sessions = json.load(f).get("sessions", {})
        except FileNotFoundError:
            sessions = {}
        rows = sessions.get(context.session_id, {}).get("working_memory", [])
        now = time.time()
        work = [MemoryItem.from_dict(dict(row, session_id=row.get("session_id") or context.session_id))
                for row in rows
                if now - float(row.get("create_time") or 0)
                < float(row.get("ttl", WORKING_MEM_DEFAULT_TTL))]
        work = select(work, context, pool="working", sources=sources)
    hits = []
    for item in [*active, *shortterm, *work]:
        content = re.sub(r"[^\w]+", " ", item.content.casefold()).strip()[:2000]
        match = SequenceMatcher(None, query, content, autojunk=False).find_longest_match()
        anchor = query[match.a:match.a + match.size].strip()
        if (len(anchor) >= 4 and (anchor == query or anchor == content
                or len(re.findall(r"[㐀-鿿]", anchor)) >= 4
                or len(anchor.split()) >= 2)):
            hits.append((item, min(1.0, len(anchor) / max(1, len(query)))))
    hits.sort(key=lambda hit: hit[1], reverse=True)
    return hits[:2]
