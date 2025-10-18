

import logging
import jsonschema
from jsonschema import Draft202012Validator, validators
from typing import Dict, Any, List


logger = logging.getLogger(__name__)


sample_jsonschema = {
    "type": "object",
    "required": ["image_path", "rooms", "walls", "icons"],
    "properties": {
        "image_path": {"type": "string"},
        "rooms": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["class_id", "polygon_coords"],
                "properties": {
                    "class_id": {"type": "integer"},
                    "polygon_coords": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["exterior", "interiors"],
                            "properties": {
                                "exterior": {
                                    "type": "array",
                                    "minItems": 3,
                                    "items": {
                                        "type": "array",
                                        "minItems": 2,
                                        "maxItems": 2,
                                        "items": {"type": "number"}
                                    }
                                },
                                "interiors": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "minItems": 3,
                                        "items": {
                                            "type": "array",
                                            "minItems": 2,
                                            "maxItems": 2,
                                            "items": {"type": "number"}
                                        }
                                    }
                                }
                            },
                            "additionalProperties": False
                        }
                    }
                },
                "additionalProperties": False
            }
        },
        "walls": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["class_id", "polygon_coords"],
                "properties": {
                    "class_id": {"type": "integer"},
                    "polygon_coords": {
                        "type": "array",
                        "minItems": 3,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number"}
                        }
                    }
                },
                "additionalProperties": False
            }
        },
        "icons": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["class_id", "polygon_coords"],
                "properties": {
                    "class_id": {"type": "integer"},
                    "polygon_coords": {
                        "type": "array",
                        "minItems": 3,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number"}
                        }
                    }
                },
                "additionalProperties": False
            }
        }
    },
    "additionalProperties": False
}


def array_accepts_tuples(validator_cls):
    # Accept both list and tuple as "array" for schema validation
    from jsonschema import validators
    tc = validator_cls.TYPE_CHECKER.redefine(
        "array", lambda checker, inst: isinstance(inst, (list, tuple))
    )
    return validators.extend(validator_cls, type_checker=tc)


def jsonschema_validate_sample(sample: Dict[str, Any],testing:bool=False) -> List[str]:
    """Validates a single sample against the expected jsonschema."""
    try:
        Validator = array_accepts_tuples(Draft202012Validator)
        Validator(sample_jsonschema).validate(instance=sample)
        # Log success when there are no errors
        if not testing:
            print(f"INFO: JSON Schema validation passed for {sample['image_path']}")
        return []
    except Exception as e:
        # If it's specifically a ValidationError, keep the original message shape
        try:
            from jsonschema import ValidationError  # local import to avoid hard dep above
            if isinstance(e, ValidationError):
                return [f"JSON Schema error at {list(e.path)}: {e.message}"]
        except Exception:
            pass
        # Fallback for any unexpected exception type
        return [f"JSON Schema validation failed: {e}"]


