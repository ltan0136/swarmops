from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from swarmops.config import Settings
from swarmops.evals.episodes import Episode, Expected, ToolReturn
from swarmops.evals.succession import succession
from swarmops.llm.fake import ScriptedSwarmModel
from swarmops.messages import message_text
from swarmops.roles import REVIEWER, AgentName
from swarmops.swarm.prompts import DEFAULT_PROMPTS, PromptSet

NEW = PromptSet("second", reviewer="Second method")


def request(n: int) -> Episode:
    expression = f"{n} + 1"
    return Episode(
        id=f"case-{n}",
        input=f"Compute {expression}",
        tool_returns=(ToolReturn("calculator", {"expression": expression}, str(n + 1)),),
        expected=Expected(contains=(f"answer: {n + 1}",)),
    )


class ReviewerVariant(ScriptedSwarmModel):
    """A fresh cohort can have a different response to the same playbook."""

    prefer_new: bool

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        result = super()._generate(messages, *args, **kwargs)
        new = any(NEW.reviewer in message_text(m) for m in messages if isinstance(m, SystemMessage))
        if (
            self.role == REVIEWER
            and not result.generations[0].message.tool_calls
            and self.prefer_new != new
        ):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="defer"))])
        return result


def first(role: AgentName, settings: Settings) -> ReviewerVariant:
    return ReviewerVariant(role=role, prefer_new=True)


def changed(role: AgentName, settings: Settings) -> ReviewerVariant:
    return ReviewerVariant(role=role, prefer_new=False)


async def test_transfer_then_negative_transfer_and_retirement(settings: Settings) -> None:
    report = await succession(
        [[request(1), request(2)], [request(3)], [request(4)], [request(5)]],
        NEW,
        settings,
        factories=[first, first, changed, changed],
    )
    rows = report["generations"]
    assert [r["inherited"] for r in rows] == ["baseline", "challenger", "challenger", "baseline"]
    assert rows[0]["transfer"]["wins"] == []
    assert rows[1]["transfer"]["wins"] == ["case-3"]
    assert rows[2]["transfer"]["losses"] == ["case-4"]
    assert report["successors"] == dict(
        new_requests=3, cold_verified=2, inherited_verified=2, wins=1, losses=1, inconclusive=0
    )
    assert "Compute" not in json.dumps(report)


async def test_exclude_duplicates_and_fail_closed_on_unknown_evidence(settings: Settings) -> None:
    repeat = Episode(id="duplicate", input=" compute  1 + 1 ")
    missing = Episode(id="no-tools", input="9 * 3", expected=Expected(contains=("27",)))
    unknown = Episode(id="unscored", input="What time is it?")
    report = await succession(
        [[request(1), request(2)], [repeat, missing, unknown]],
        NEW,
        settings,
        factories=[first, first],
    )
    second = report["generations"][1]
    assert second["excluded_repeats"] == ["duplicate"]
    assert second["transfer"]["inconclusive"] == ["no-tools", "unscored"]
    assert second["next_playbook"] == "baseline"


async def test_refuse_leakage_by_id_and_identical_choices(settings: Settings) -> None:
    with pytest.raises(ValueError, match="unique"):
        await succession([[request(1)], [request(1)]], NEW, settings)
    with pytest.raises(ValueError, match="distinct"):
        await succession([[request(1)], [request(2)]], DEFAULT_PROMPTS, settings)
    report = await succession([[request(1)], [request(2)]], NEW, settings, factories=[first, first])
    assert report["generations"][1]["inherited"] == "baseline"
