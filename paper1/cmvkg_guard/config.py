import os
from dataclasses import dataclass
import torch

@dataclass
class CMVKGConfig:
    """Configuration for CMVKG-Guard."""
    
    # Model Configuration
    vlm_model_path: str = "llava-hf/llava-1.5-7b-hf"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # DH-MMKG Configuration
    conceptnet_endpoint: str = "http://api.conceptnet.io"
    
    # Verification Weights
    weight_visual: float = 0.3
    weight_kg: float = 0.4
    weight_reasoning: float = 0.3
    
    # Correction Configuration
    base_threshold: float = 0.7
    correction_lambda: float = 0.6
    
    # Ablation Flags
    use_external_kg: bool = True
    
    def __post_init__(self):
        if os.environ.get("CMVKG_VLM_MODEL"):
            self.vlm_model_path = os.environ.get("CMVKG_VLM_MODEL")
