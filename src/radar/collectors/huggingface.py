"""HuggingFace collector: rolling 30-day downloads and likes per model and dataset.

``GET https://huggingface.co/api/{models|datasets}?author={org}`` returns each repository's
``downloads`` (a rolling 30-day counter maintained by the Hub) and ``likes``. The absolute number
matters less than its trend across repeated snapshots, which is why every run stores a new
observation per repository (``source_ref`` is ``models/<id>`` or ``datasets/<id>``).
"""

from datetime import datetime
from typing import Any

from src.radar.http import ThrottledClient
from src.radar.models import CollectorError, CollectorOutput, CompanyTarget, RawSignal

API = "https://huggingface.co/api"


def _count(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


class HuggingFaceCollector:
    name = "huggingface"

    def __init__(self, *, max_items: int = 20, kinds: tuple[str, ...] = ("models", "datasets")):
        if not 1 <= max_items <= 100:
            raise ValueError("max_items must be between 1 and 100")
        if not kinds or any(kind not in {"models", "datasets"} for kind in kinds):
            raise ValueError("kinds must be a non-empty subset of 'models' and 'datasets'")
        self._max_items = max_items
        self._kinds = kinds

    def applies_to(self, target: CompanyTarget) -> bool:
        return bool(target.huggingface_org)

    async def collect(
        self, target: CompanyTarget, client: ThrottledClient, now: datetime
    ) -> CollectorOutput:
        org = target.huggingface_org
        if not org:
            raise CollectorError("no HuggingFace organisation configured")
        signals: list[RawSignal] = []
        warnings: list[str] = []

        for kind in self._kinds:
            data = await client.get_json(
                f"{API}/{kind}",
                params={
                    "author": org,
                    "sort": "downloads",
                    "direction": -1,
                    "limit": self._max_items,
                    "expand[]": ["downloads", "likes"],
                },
            )
            if not isinstance(data, list):
                raise CollectorError(f"unexpected {kind} listing for {org!r}")
            if not data:
                warnings.append(f"no public {kind} found for {org!r}")
            for item in data:
                if not isinstance(item, dict):
                    continue
                repo_id = item.get("id") or item.get("modelId")
                if not isinstance(repo_id, str) or not repo_id:
                    continue
                ref = f"{kind}/{repo_id}"
                downloads = _count(item.get("downloads"))
                likes = _count(item.get("likes"))
                if downloads is not None:
                    signals.append(
                        RawSignal(
                            signal_type="hf_downloads",
                            source="huggingface",
                            value=float(downloads),
                            unit="downloads/30d",
                            observed_at=now,
                            source_ref=ref,
                            window_days=30,
                            payload={"kind": kind, "id": repo_id},
                        )
                    )
                if likes is not None:
                    signals.append(
                        RawSignal(
                            signal_type="hf_likes",
                            source="huggingface",
                            value=float(likes),
                            unit="likes",
                            observed_at=now,
                            source_ref=ref,
                            payload={"kind": kind, "id": repo_id},
                        )
                    )
        return CollectorOutput(signals=tuple(signals), warnings=tuple(warnings))
