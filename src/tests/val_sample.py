
from __future__ import annotations
from typing import Any, Dict, List, Tuple, Union


Number = Union[int, float]
Point  = Union[Tuple[Number, Number], List[Number]]


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_point(pt: Any) -> bool:
    return (
        isinstance(pt, (list, tuple)) and
        len(pt) == 2 and
        _is_number(pt[0]) and _is_number(pt[1])
    )


def _is_ring(points: Any, min_len: int = 3) -> bool:
    return isinstance(points, list) and len(points) >= min_len and all(_is_point(p) for p in points)


def _validate_room_poly(poly: Any, errors: List[str], path: str) -> None:
    if not isinstance(poly, dict):
        errors.append(f"{path}: each room polygon must be an object with 'exterior' and 'interiors'")
        return
    if "exterior" not in poly or "interiors" not in poly:
        errors.append(f"{path}: missing 'exterior' or 'interiors'")
        return
    if not _is_ring(poly["exterior"], min_len=3):
        errors.append(f"{path}.exterior must be a list of ≥3 [x,y] points")
    if not isinstance(poly["interiors"], list):
        errors.append(f"{path}.interiors must be a list of rings")
    else:
        for i, hole in enumerate(poly["interiors"]):
            if not _is_ring(hole, min_len=3):
                errors.append(f"{path}.interiors[{i}] must be a list of ≥3 [x,y] points")


def _validate_poly_points(points: Any, errors: List[str], path: str) -> None:
    # Used for walls/icons
    if not _is_ring(points, min_len=3):
        errors.append(f"{path} must be a list of ≥3 [x,y] points")


def _validate_items(
    items: Any,
    kind: str,
    use_room_shape: bool,
    errors: List[str],
    base_path: str
) -> None:
    if not isinstance(items, list):
        errors.append(f"{base_path} must be a list")
        return
    for idx, obj in enumerate(items):
        p = f"{base_path}[{idx}]"
        if not isinstance(obj, dict):
            errors.append(f"{p} must be an object")
            continue
        if "class_id" not in obj:
            errors.append(f"{p}.class_id missing")
        elif not isinstance(obj["class_id"], int):
            errors.append(f"{p}.class_id must be int")
        if "polygon_coords" not in obj:
            errors.append(f"{p}.polygon_coords missing")
            continue
        if use_room_shape:
            # rooms: list of {'exterior': [...], 'interiors': [...]}
            if not isinstance(obj["polygon_coords"], list):
                errors.append(f"{p}.polygon_coords must be a list of polygon-objects")
            else:
                for j, poly in enumerate(obj["polygon_coords"]):
                    _validate_room_poly(poly, errors, f"{p}.polygon_coords[{j}]")
        else:
            # walls/icons: list of [x,y] pairs (single ring, no holes)
            _validate_poly_points(obj["polygon_coords"], errors, f"{p}.polygon_coords")


def validate_sample(sample: Dict[str, Any], testing:bool=False) -> List[str]:
    """Validate a single sample dict. Returns a list of human-readable errors (empty = valid)."""
    errors: List[str] = []
    # Required top-level keys
    required = ["image_path", "rooms", "walls", "icons"]
    for k in required:
        if k not in sample:
            errors.append(f"Missing top-level key: {k}")
    if "image_path" in sample and not isinstance(sample["image_path"], str):
        errors.append("image_path must be a string")

    # Validate sections
    if "rooms" in sample:
        _validate_items(sample["rooms"], "rooms", use_room_shape=True, errors=errors, base_path="rooms")
    if "walls" in sample:
        _validate_items(sample["walls"], "walls", use_room_shape=False, errors=errors, base_path="walls")
    if "icons" in sample:
        _validate_items(sample["icons"], "icons", use_room_shape=False, errors=errors, base_path="icons")
    if not errors:
        if not testing:
            print(f"INFO: Success no errors with generic sample validation for {sample['image_path']}")
    
    return errors


# Convenience assert-style checker
def assert_valid_sample(sample: Dict[str, Any]) -> None:
    errs = validate_sample(sample)
    if errs:
        raise ValueError("Schema validation failed:\n  - " + "\n  - ".join(errs))



#