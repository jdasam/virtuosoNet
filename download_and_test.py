from huggingface_hub import hf_hub_download
from pathlib import Path
import subprocess
import sys

REPO_ID = "dasaem/virtuosonet"
SAVE_DIR = Path("pretrained_weights/han_measnote_gru")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading checkpoint from HuggingFace...")
ckpt_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="checkpoint_best.pt",
    local_dir=SAVE_DIR,
)
hf_hub_download(
    repo_id=REPO_ID,
    filename="han_measnote_gru.yml",
    local_dir=SAVE_DIR,
)
print(f"Downloaded to {SAVE_DIR}")

print("\nRunning inference...")
cmd = [
    sys.executable, "-m", "virtuoso",
    "--session_mode=inference",
    f"--checkpoint={ckpt_path}",
    "--yml_path=pretrained_weights/han_measnote_gru/han_measnote_gru.yml",
    "--xml_path=test_pieces/bps_17_1/musicxml_cleaned.musicxml",
    "--composer=Beethoven",
    "--model_code=beethoven",
]
result = subprocess.run(cmd, cwd=Path(__file__).parent)
sys.exit(result.returncode)
