"""Poker44 miner shim -- variant B (poker-histblend-b1).

Keep this file thin. The bot-detection logic lives in `poker44_model/`. The validator
scores one risk value per chunk returned by `poker44_model.score_batch`.

Manifest transparency: `implementation_sha256` hashes only the SERVED CODE (this file plus
the poker44_model/*.py pipeline), so anyone cloning the public repo at the served commit can
reproduce it exactly. The trained weights (poker44_model/model.joblib) are NOT committed --
they are attested separately by `artifact_sha256` (and, if you host the file, POKER44_MODEL_ARTIFACT_URL),
so the served model's integrity is verifiable without publishing the artifact itself.
"""

import hashlib
import time
from pathlib import Path
from typing import Tuple

import bittensor as bt

from poker44.base.miner import BaseMinerNeuron
from poker44.utils.model_manifest import (
    build_local_model_manifest,
    evaluate_manifest_compliance,
    manifest_digest,
)
from poker44.validator.synapse import DetectionSynapse
from poker44_model import score_batch
from poker44_model.capture import save_capture


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Miner(BaseMinerNeuron):
    """Poker44 miner (variant B) that delegates scoring to the participant-owned model."""

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        bt.logging.info("🤖 Poker44 Miner started (variant B / poker-histblend-b1)")
        repo_root = Path(__file__).resolve().parents[1]
        # implementation_sha256 hashes the SERVED CODE ONLY (reproducible from the public
        # repo). model.joblib is intentionally excluded and attested via artifact_sha256.
        implementation_files = [
            Path(__file__).resolve(),
            repo_root / "poker44_model" / "__init__.py",
            repo_root / "poker44_model" / "detector.py",
            repo_root / "poker44_model" / "features.py",
            repo_root / "poker44_model" / "capture.py",
        ]
        model_path = repo_root / "poker44_model" / "model.joblib"
        artifact_sha256 = _sha256_file(model_path) if model_path.exists() else ""

        # Identity defaults below are overridden by POKER44_MODEL_* env vars (see
        # miner.env.example / .env). repo_url is intentionally blank so a missing config
        # fails loudly (opaque) instead of silently pointing at the upstream reference repo.
        self.model_manifest = build_local_model_manifest(
            repo_root=repo_root,
            implementation_files=implementation_files,
            defaults={
                "model_name": "poker-histblend-b1",
                "model_version": "1",
                "framework": "histgbm+extratrees+lightgbm-stack",
                "license": "MIT",
                "repo_url": "",
                "artifact_sha256": artifact_sha256,
                "notes": "Rank-fused ensemble anchored on a HistGradientBoosting+ExtraTrees+LightGBM stack, plus monotone LightGBM and PCA->MLP bags; tail-power weighted-mean rank fusion (0.44/0.16/0.40); strictly-monotone FPR-capped reward-fit decision layer, no isotonic.",
                "open_source": True,
                "inference_mode": "remote",
                "training_data_statement": (
                    "Trained on the public Poker44 benchmark (api.poker44.net/api/v1/benchmark) "
                    "sanitized chunk payloads across released source dates; sanitization-invariant "
                    "behavioral features only."
                ),
                "training_data_sources": ["poker44-public-benchmark"],
                "private_data_attestation": (
                    "This miner does not train on validator-only evaluation data."
                ),
            },
        )
        self.manifest_compliance = evaluate_manifest_compliance(self.model_manifest)
        self.manifest_digest = manifest_digest(self.model_manifest)
        self._log_manifest_startup(repo_root)

        bt.logging.info(f"Axon created: {self.axon}")

    def _log_manifest_startup(self, repo_root: Path) -> None:
        bt.logging.info("Open-sourced miner manifest standard active for this miner.")
        bt.logging.info(
            f"Miner transparency status: {self.manifest_compliance['status']} "
            f"(missing_fields={self.manifest_compliance['missing_fields']})"
        )
        bt.logging.info(
            f"Manifest summary | model={self.model_manifest.get('model_name', '')} "
            f"version={self.model_manifest.get('model_version', '')} "
            f"repo={self.model_manifest.get('repo_url', '')} "
            f"commit={self.model_manifest.get('repo_commit', '')} "
            f"open_source={self.model_manifest.get('open_source')}"
        )
        bt.logging.info(
            f"Manifest digest={self.manifest_digest} "
            f"impl_sha256={self.model_manifest.get('implementation_sha256', '')[:16]} "
            f"artifact_sha256={self.model_manifest.get('artifact_sha256', '')[:16]} "
            f"inference_mode={self.model_manifest.get('inference_mode', '')}"
        )
        if not self.model_manifest.get("repo_url"):
            bt.logging.warning(
                "POKER44_MODEL_REPO_URL is not set — the served manifest will be 'opaque'. "
                "Set it (and POKER44_MODEL_REPO_COMMIT) before competing. See miner.env.example."
            )
        bt.logging.info(
            f"Miner prep docs available | miner_doc={repo_root / 'docs' / 'miner.md'}"
        )

    async def forward(self, synapse: DetectionSynapse) -> DetectionSynapse:
        """Assign one bot-risk score per chunk using the participant-owned model."""
        chunks = synapse.chunks or []
        scores = score_batch(chunks)
        synapse.risk_scores = scores
        synapse.predictions = [s >= 0.5 for s in scores]
        synapse.model_manifest = dict(self.model_manifest)
        bt.logging.info(f"Scored {len(chunks)} chunks; predictions={synapse.predictions}")
        try:
            save_capture(
                chunks, scores, synapse.predictions,
                model_name=self.model_manifest.get("model_name", ""),
                model_version=self.model_manifest.get("model_version", ""),
                impl_sha256=self.model_manifest.get("implementation_sha256", ""),
                uid=getattr(self, "uid", None),
                hotkey=getattr(getattr(self, "wallet", None), "hotkey", None)
                and self.wallet.hotkey.ss58_address,
            )
        except Exception:
            pass
        return synapse

    async def blacklist(self, synapse: DetectionSynapse) -> Tuple[bool, str]:
        """Determine whether to blacklist incoming requests."""
        return self.common_blacklist(synapse)

    async def priority(self, synapse: DetectionSynapse) -> float:
        """Assign priority based on caller's stake."""
        return self.caller_priority(synapse)


if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("Poker44 miner running...")
        while True:
            bt.logging.info(
                f"Miner UID: {miner.uid} | Incentive: {miner.metagraph.I[miner.uid]}"
            )
            time.sleep(5 * 60)
