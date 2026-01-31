
from huggingface_hub import snapshot_download
local_dir = "models/all-MiniLM-L6-v2"
snapshot_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    local_dir=local_dir,
    local_dir_use_symlinks=False
)
print(f"Downloaded to {local_dir}")
