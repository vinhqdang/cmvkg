from PIL import Image
from typing import Optional, List
from .schema import DHMMKG, Node
from .visual import VisualSceneGraphExtractor
from .knowledge import KnowledgeIntegrator

class DHMMKGBuilder:
    """Builder for the Dynamic Hierarchical Multimodal Knowledge Graph."""
    
    def __init__(self, device: str = "cpu", use_external_kg: bool = True, conceptnet_endpoint: str = "http://api.conceptnet.io"):
        self.visual_extractor = VisualSceneGraphExtractor(device=device)
        self.use_external_kg = use_external_kg
        self.knowledge_integrator = KnowledgeIntegrator(conceptnet_endpoint=conceptnet_endpoint) if use_external_kg else None
        
    def build(self, image: Image.Image, query: str) -> DHMMKG:
        """
        Builds the initial DH-MMKG from image and query.
        """
        graph = DHMMKG()
        
        # 1. Visual Phase
        nodes, edges, context = self.visual_extractor.extract(image)
        for node in nodes:
            graph.add_node(node)
        for edge in edges:
            graph.add_edge(edge)
        graph.scene_context = context
        
        # 2. Knowledge Enrichment Phase (Initial)
        if self.use_external_kg and self.knowledge_integrator is not None:
            for node in nodes:
                if node.type == "object":
                    enrichment = self.knowledge_integrator.enrich_entity(node.label)
                    if enrichment.get("conceptnet_relations"):
                        node.attributes["external_knowledge"] = enrichment
            
            # 3. Query Analysis
            query_terms = query.split()
            for term in query_terms:
                if len(term) > 3:
                    matched = any(term.lower() in node.label.lower() for node in nodes)
                    if not matched:
                        enrichment = self.knowledge_integrator.enrich_entity(term)
                        new_node = Node(
                            id=f"ext_{term}",
                            label=term,
                            type="concept",
                            source="external_kb",
                            attributes={"external_knowledge": enrichment}
                        )
                        graph.add_node(new_node)
                    
        return graph
