"""Test whether choosing a playbook on predecessor evidence helps fresh teams.

Each chronological batch runs both playbooks in new swarms. Only the choice of
playbook survives turnover. The next choice cannot affect the batch just scored.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from swarmops.config import Settings, get_settings
from swarmops.evals.episodes import Episode, load_episodes
from swarmops.evals.runner import EpisodeResult, run_cell
from swarmops.llm import get_chat_model
from swarmops.swarm.graph import ModelFactory
from swarmops.swarm.prompts import DEFAULT_PROMPTS, PromptSet


def _valid(row: EpisodeResult) -> bool:
    return row.scored and not row.error and not row.replay_misses and not row.replay_reused


def _paired(
    baseline: Sequence[EpisodeResult], challenger: Sequence[EpisodeResult]
) -> dict[str, list[str]]:
    changes: dict[str, list[str]] = {"wins": [], "losses": [], "inconclusive": []}
    for old, new in zip(baseline, challenger, strict=True):
        if old.episode_id != new.episode_id:
            raise ValueError("unpaired results")
        if not (_valid(old) and _valid(new)):
            changes["inconclusive"].append(old.episode_id)
        elif old.success != new.success:
            changes["wins" if new.success else "losses"].append(old.episode_id)
    return changes


async def succession(
    batches: Sequence[Sequence[Episode]],
    challenger: PromptSet,
    settings: Settings,
    *,
    baseline: PromptSet = DEFAULT_PROMPTS,
    min_wins: int = 2,
    factories: Sequence[ModelFactory] | None = None,
) -> dict:
    """Evaluate cold and inherited choices against new work, then update for the next team."""
    if len(batches) < 2 or min_wins < 1 or baseline.fingerprint == challenger.fingerprint:
        raise ValueError("provide two or more batches, distinct playbooks and positive min_wins")
    if factories is not None and len(factories) != len(batches):
        raise ValueError("supply one model factory per generation")
    ids: set[str] = set()
    for batch in batches:
        if not batch:
            raise ValueError("empty generation")
        for episode in batch:
            if not episode.id.strip() or episode.id in ids:
                raise ValueError("episode IDs must be unique across generations")
            ids.add(episode.id)

    active = "baseline"
    seen: set[str] = set()
    history = []
    for generation, batch in enumerate(batches, 1):
        fresh, repeated = [], []
        for episode in batch:
            key = " ".join(episode.input.casefold().split())
            if not key:
                raise ValueError("empty request")
            if key in seen:
                repeated.append(episode.id)
            else:
                fresh.append(episode)
                seen.add(key)
        # Each run_cell compiles a new graph per episode. A missed call never runs live.
        factory = factories[generation - 1] if factories is not None else get_chat_model
        results = {}
        for name, prompts in (("baseline", baseline), ("challenger", challenger)):
            results[name] = await run_cell(
                fresh, settings, prompts, model_factory=factory, on_miss="error"
            )
        evidence = _paired(results["baseline"], results["challenger"])
        transfer = _paired(results["baseline"], results[active])
        following = active
        if evidence["inconclusive"] or evidence["losses"]:
            following = "baseline"
        elif len(evidence["wins"]) >= min_wins:
            following = "challenger"
        history.append(
            {
                "generation": generation,
                "inherited": active,
                "new_requests": len(fresh),
                "excluded_repeats": repeated,
                "cold_verified": sum(_valid(r) and r.success for r in results["baseline"]),
                "inherited_verified": sum(_valid(r) and r.success for r in results[active]),
                "transfer": transfer,
                "challenger_evidence": evidence,
                "next_playbook": following,
            }
        )
        active = following

    successors = history[1:]
    return {
        "provider": settings.llm_provider if factories is None else "custom",
        "playbooks": {"baseline": baseline.fingerprint, "challenger": challenger.fingerprint},
        "min_wins": min_wins,
        "successors": {
            "new_requests": sum(row["new_requests"] for row in successors),
            "cold_verified": sum(row["cold_verified"] for row in successors),
            "inherited_verified": sum(row["inherited_verified"] for row in successors),
            **{
                key: sum(len(row["transfer"][key]) for row in successors)
                for key in ("wins", "losses", "inconclusive")
            },
        },
        "generations": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", type=Path, help="oldest first, JSONL episodes")
    parser.add_argument("--challenger", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--min-wins", type=int, default=2)
    args = parser.parse_args()
    report = asyncio.run(
        succession(
            [load_episodes(p) for p in args.batches],
            PromptSet.from_json(args.challenger),
            get_settings(),
            baseline=PromptSet.from_json(args.baseline) if args.baseline else DEFAULT_PROMPTS,
            min_wins=args.min_wins,
        )
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
