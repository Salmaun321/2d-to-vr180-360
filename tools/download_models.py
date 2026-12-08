"""Baixa os checkpoints do Video Depth Anything (Large e Small) para third_party/."""
import os

from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "third_party", "Video-Depth-Anything", "checkpoints")
for repo, name in [("depth-anything/Video-Depth-Anything-Large", "video_depth_anything_vitl.pth"),
                   ("depth-anything/Video-Depth-Anything-Small", "video_depth_anything_vits.pth")]:
    if os.path.isfile(os.path.join(DST, name)):
        print("ok", name)
        continue
    print("baixando", name)
    hf_hub_download(repo, name, local_dir=DST)
