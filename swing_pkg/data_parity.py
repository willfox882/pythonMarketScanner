from typing import Dict, Any

def compute_field_quality(field_values: Dict[str, Any]) -> float:
    if not field_values:
        return 0.0
        
    total_fields = len(field_values)
    quality_score = 0.0
    
    for key, value in field_values.items():
        # Check completeness
        if value is not None and value != "":
            # Basic completeness points
            score = 1.0
            
            # Check provenance flags if it's a dict
            if isinstance(value, dict):
                if value.get("is_stale", False):
                    score *= 0.5
                if value.get("is_imputed", False):
                    score *= 0.8
                    
            quality_score += score
            
    return quality_score / total_fields
