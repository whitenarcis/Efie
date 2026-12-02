"""
Тесты оценки важности памяти и связанных с ней правок.

Регрессия, ради которой всё это: прежний `estimate_importance` искал маркеры
ПОДСТРОКОЙ, поэтому «который» засчитывался как «кот», «положил» — как «жил»,
«радио» — как «рад», а «надо»/«нужно» считались договорённостью. Почти любая
запись набирала важность >= 0.6 и перестала попадать под ночное сжатие —
фича работала ровно наоборот задуманному.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from efi.llm.schemas import (
    Choice,
    DiaryEntry,
    DiaryEntryMetadata,
    DiaryQueryOptions,
    Message,
    Response,
    Role,
)
from efi.memory.consolidation import DiaryConsolidator
from efi.memory.diary import Diary
from efi.memory.importance import (
    DEFAULT_IMPORTANCE,
    estimate_importance,
    is_important,
    score_importance,
)


def _entry(body: str, **meta: object) -> DiaryEntry:
    return DiaryEntry(id="e", metadata=DiaryEntryMetadata(**meta), body=body)


class _NoopRouter:
    """Консолидатор без LLM: prune и важность модель не трогают вовсе."""

    async def chat(self, role: object, params: object, session: object) -> Response:
        raise AssertionError("эта операция не должна обращаться к модели")


class _SummaryRouter:
    """Возвращает фиксированную «сводку» — для проверки сжатия старых записей."""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, role: object, params: object, session: object) -> Response:
        self.calls += 1
        return Response(
            choices=[Choice(message=Message(role=Role.ASSISTANT, content="сжатая сводка старых записей"))]
        )


# -- оценка важности: границы слов, а не подстроки ----------------------------


def test_substrings_do_not_pose_as_markers() -> None:
    """«которое»/«положил»/«радио» не содержат настоящих маркеров."""
    text = "Положил в ящик радио, которое нашёл на балконе."
    # Оставалась бы база 0.3: подстрочный матчинг дал бы 0.8 и объявил бы
    # рутинную запись важной.
    assert estimate_importance(_entry(text)) == 0.3


def test_real_markers_still_count() -> None:
    """Настоящие слова-маркеры по-прежнему поднимают важность."""
    assert estimate_importance(_entry("У него живёт кот, и он этому очень рад.")) > 0.5


def test_modal_words_alone_are_not_agreements() -> None:
    """«надо»/«нужно» — модальные слова, а не договорённость: убраны из маркеров."""
    assert estimate_importance(_entry("Надо бы разобрать полку, нужно давно.")) == 0.3


def test_agreement_raises_importance() -> None:
    assert estimate_importance(_entry("Договорились встретиться в пятницу.")) >= 0.55


def test_multiword_markers_tolerate_extra_whitespace() -> None:
    """«не  забыть» с двойным пробелом — та же договорённость, что и «не забыть»."""
    assert estimate_importance(_entry("Главное — не  забыть про встречу.")) >= 0.55


def test_emotional_marker_raises_importance() -> None:
    assert estimate_importance(_entry("Меня это взбесило.")) >= 0.5


def test_empty_body_is_just_the_base() -> None:
    assert estimate_importance(_entry("")) == 0.3


# -- score_importance / is_important -----------------------------------------


def test_score_importance_uses_stored_value_when_set() -> None:
    assert score_importance(_entry("рутина без смысла", importance=0.9)) == 0.9


def test_score_importance_recomputes_the_default() -> None:
    fresh = _entry("Договорились встретиться в пятницу.")  # importance = DEFAULT_IMPORTANCE
    assert fresh.metadata.importance == DEFAULT_IMPORTANCE
    assert score_importance(fresh) == estimate_importance(fresh) != DEFAULT_IMPORTANCE


def test_is_important_matches_the_score() -> None:
    assert is_important(_entry("Меня это взбесило, договорились завтра")) is True
    assert is_important(_entry("обычная рутина без нового смысла")) is False


# -- prune_low_importance -----------------------------------------------------


async def test_prune_removes_old_unused_junk(tmp_path: Path) -> None:
    diary = Diary(tmp_path / "diary")
    await diary.save(
        DiaryEntry(
            id="junk",
            metadata=DiaryEntryMetadata(created_at=datetime.now(UTC) - timedelta(days=90)),
            body="опять сходил за хлебом",
        )
    )
    consolidator = DiaryConsolidator(diary, _NoopRouter(), rag=None)  # type: ignore[arg-type]

    assert await consolidator.prune_low_importance() == 1
    assert await diary.get("junk") is None


async def test_prune_keeps_ground_truth_used_and_important(tmp_path: Path) -> None:
    diary = Diary(tmp_path / "diary")
    old = datetime.now(UTC) - timedelta(days=90)
    await diary.save(
        DiaryEntry(id="truth", metadata=DiaryEntryMetadata(confidence=1.0, created_at=old), body="подтверждено")
    )
    await diary.save(
        DiaryEntry(id="used", metadata=DiaryEntryMetadata(created_at=old, usage_count=3), body="это искали")
    )
    await diary.save(
        DiaryEntry(id="important", metadata=DiaryEntryMetadata(created_at=old, importance=0.9), body="важное")
    )
    consolidator = DiaryConsolidator(diary, _NoopRouter(), rag=None)  # type: ignore[arg-type]

    assert await consolidator.prune_low_importance() == 0
    assert {entry.id for entry in await diary.all_entries()} == {"truth", "used", "important"}


async def test_prune_leaves_fresh_entries_alone(tmp_path: Path) -> None:
    diary = Diary(tmp_path / "diary")
    await diary.save(DiaryEntry(id="fresh", body="сегодняшняя запись"))
    consolidator = DiaryConsolidator(diary, _NoopRouter(), rag=None)  # type: ignore[arg-type]

    assert await consolidator.prune_low_importance() == 0
    assert await diary.get("fresh") is not None


# -- важные записи переживают сжатие -----------------------------------------


async def test_important_entries_are_not_compressed(tmp_path: Path) -> None:
    diary = Diary(tmp_path / "diary")
    old = datetime.now(UTC) - timedelta(days=60)
    await diary.save(DiaryEntry(id="junk1", metadata=DiaryEntryMetadata(created_at=old), body="сходил за хлебом"))
    await diary.save(DiaryEntry(id="junk2", metadata=DiaryEntryMetadata(created_at=old), body="посмотрел сериал"))
    await diary.save(
        DiaryEntry(
            id="vital",
            metadata=DiaryEntryMetadata(created_at=old, importance=0.9),
            body="мы договорились навсегда",
        )
    )
    router = _SummaryRouter()
    consolidator = DiaryConsolidator(diary, router, rag=None)  # type: ignore[arg-type]

    merged = await consolidator.summarize_stale_entries(older_than=timedelta(days=30))

    remaining = {entry.id for entry in await diary.all_entries()}
    assert merged is not None
    assert "vital" in remaining, "важная запись не должна уходить в пересказ"
    assert "junk1" not in remaining and "junk2" not in remaining


# -- chat-буст ----------------------------------------------------------------


async def test_search_boosts_entries_from_the_same_chat(tmp_path: Path) -> None:
    diary = Diary(tmp_path / "diary")
    # Одинаковое (не идеальное) сходство: разница — только в chat-бусте.
    # Именно не 1.0, иначе буст срезался бы финальным clip в [0, 1].
    await diary.save(DiaryEntry(id="generic", metadata=DiaryEntryMetadata(embedding=[0.8, 0.6]), body="общее"))
    await diary.save(
        DiaryEntry(id="mine", metadata=DiaryEntryMetadata(embedding=[0.8, 0.6], chat_ids=[42]), body="из этого чата")
    )
    query = [1.0, 0.0]
    options = DiaryQueryOptions(max_entry_count=10)

    plain = await diary.query(query, options)
    same_chat = await diary.query(query, options, chat_id=42)
    other_chat = await diary.query(query, options, chat_id=999)

    def pick(results: list, entry_id: str) -> float:
        return next(r.relatedness for r in results if r.entry.id == entry_id)

    assert pick(plain, "mine") == pick(plain, "generic"), "без chat_id буста нет"
    assert pick(same_chat, "mine") > pick(same_chat, "generic"), "запись этого чата должна всплывать выше"
    assert pick(other_chat, "mine") == pick(other_chat, "generic"), "чужой chat_id буста не даёт"
