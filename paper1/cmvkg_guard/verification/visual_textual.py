import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import Dict, Any

class VisualTextualVerifier:
    """Layer 1: Verifies alignment between token/text and visual content."""
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model_id = "openai/clip-vit-base-patch32"
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id).to(device)

    def verify(self, token: str, image: Image.Image, context: str = "") -> Dict[str, float]:
        """
        Computes visual-textual verification scores.
        """
        # 1. Semantic Similarity (CLIP)
        # We compare the token (or short context) with the image
        text_input = [token]
        if context:
             # Optionally include some context for better disambiguation
             # But strictly we want to see if the *token* is visually grounded
             
             # STOPWORD CHECK:
             # Common stopwords usually have low visual grounding but are not hallucinations.
             stopwords = {"the", "is", "are", "on", "in", "at", "of", "a", "an", "and"}
             if token.lower() in stopwords:
                 return {
                    "semantic_sim": 1.0, # Pass stopwords
                    "var_score": 0.5,
                    "spatial_score": 1.0
                 }
                 
             pass
             
        inputs = self.processor(
            text=text_input, images=image, return_tensors="pt", padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
        
        similarity = outputs.logits_per_image.item() / 100.0
        
        # Default neutral VAR when VLM attention weights are not exposed
        var_score = 0.5 
        
        return {
            "semantic_sim": min(max(similarity, 0.0), 1.0),
            "var_score": var_score,
            "spatial_score": 1.0
        }
