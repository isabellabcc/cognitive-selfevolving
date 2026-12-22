"""02. Run the revised AIME checkpoint panel with Qwen2.5-3B-Instruct."""

from pathlib import Path

from ..aime_checkpoint_rollout import main


if __name__ == "__main__":
    main(default_run_batch="aime24_checkpoint_rollout_003",
         default_config=Path("configs/aime2024_checkpoint_long_context.yaml"))
