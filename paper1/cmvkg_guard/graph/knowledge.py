import requests
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)

class KnowledgeIntegrator:
    """Integrates external knowledge from ConceptNet."""
    
    def __init__(self, conceptnet_endpoint: str = "http://api.conceptnet.io"):
        self.conceptnet_endpoint = conceptnet_endpoint.rstrip("/")
        self.session = requests.Session()
        self.headers = {'User-Agent': 'CMVKG-Guard-Bot/1.0'}

    def query_conceptnet(self, term: str) -> List[Dict[str, Any]]:
        """Queries ConceptNet for related terms."""
        url = f"{self.conceptnet_endpoint}/c/en/{term}"
        try:
            response = self.session.get(url, headers=self.headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            edges = []
            for edge in data.get('edges', [])[:10]:
                edges.append({
                    'rel': edge['rel']['label'],
                    'start': edge['start']['label'],
                    'end': edge['end']['label'],
                    'weight': edge['weight']
                })
            return edges
        except Exception as e:
            logger.error(f"ConceptNet query failed: {e}")
            return []

    def enrich_entity(self, entity_label: str) -> Dict[str, Any]:
        """Enriches an entity with ConceptNet relations."""
        conceptnet_data = self.query_conceptnet(entity_label)
        return {
            "entity": entity_label,
            "conceptnet_relations": conceptnet_data
        }
