from .base_vlm import BaseVLMDriver
from .llava_driver import LLaVADriver

def get_vlm_driver(model_name: str) -> BaseVLMDriver:
    if "llava" in model_name.lower():
        return LLaVADriver()
    raise ValueError(f"Unsupported model: {model_name}. Only a LLaVA-1.5 driver is implemented.")
