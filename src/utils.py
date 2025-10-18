
from __future__ import annotations

import torch
import numpy as np
from typing import List, Dict, Any
from src.convert import AnnotatedSample


def build_serializable_rooms_cls_polys_and_icons(samples: List[AnnotatedSample]) -> List[Dict[str, Any]]:
    """
    Takes a list of AnnotatedSample and serializes to expected json schema.
    """
    serialized_samples = []
    
    # validation_stats = {"total": 0, "empty_rooms": 0, "invalid_coords": 0}
    
    for sample in samples:
        # validation_stats["total"] += 1
        # if len(sample.rooms) == 0:
        #     validation_stats["empty_rooms"] += 1
        # coord_check = all(
        #     isinstance(coord, list) and len(coord) == 2 
        #     for wall in sample.walls 
        #     for coord in wall.get("polygon_coords", [])
        # )
        # if not coord_check:
        #     validation_stats["invalid_coords"] += 1
        
        # convert the sample to a dictionary with proper data types
        serialized = {
            "image_path": str(sample.image_path),
            "rooms": _serialize_rooms(sample.rooms),
            "walls": _serialize_walls_or_icons(sample.walls),
            "icons": _serialize_walls_or_icons(sample.icons)
        }
        serialized_samples.append(serialized)
    
    return serialized_samples


def _serialize_rooms(rooms: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    serialized_rooms = []
    
    for room in rooms:
        serialized_room = {
            "class_id": int(room["class_id"]),
            "polygon_coords": []
        }
        
        for poly_coord in room["polygon_coords"]:
            serialized_poly = {
                "exterior": _serialize_coordinate_list(poly_coord["exterior"]),
                "interiors": [_serialize_coordinate_list(interior) for interior in poly_coord["interiors"]]
            }
            serialized_room["polygon_coords"].append(serialized_poly)
            
        serialized_rooms.append(serialized_room)
    
    return serialized_rooms


def _serialize_walls_or_icons(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    serialized_items = []
    
    for item in items:
        serialized_item = {
            "class_id": int(item["class_id"]),
            "polygon_coords": _serialize_coordinate_list(item["polygon_coords"])
        }
        serialized_items.append(serialized_item)
    
    return serialized_items


def _serialize_coordinate_list(coords: List[List[float]]) -> List[List[float]]:
    serialized_coords = []
    
    for coord_pair in coords:
        # handle different input formats and convert to float
        # type_mapping = {
        #     'ndarray': lambda x: float(x.item()) if x.ndim == 0 else float(x[0]),
        #     'Tensor': lambda x: float(x.cpu().item()) if x.numel() == 1 else float(x[0]),
        #     'list': lambda x: float(x),
        #     'tuple': lambda x: float(x)
        # }
        
        if isinstance(coord_pair, (list, tuple)):
            x, y = coord_pair[0], coord_pair[1]
        elif hasattr(coord_pair, '__getitem__'):  # numpy arrays, tensors
            x, y = coord_pair[0], coord_pair[1]
        else:
            raise ValueError(f"Unsupported coordinate format: {type(coord_pair)}")
        
        # convert to native Python float
        if isinstance(x, (np.ndarray, torch.Tensor)):
            x = float(x.item())
        elif hasattr(x, 'item'):
            x = float(x.item())  
        else:
            x = float(x)
            
        if isinstance(y, (np.ndarray, torch.Tensor)):
            y = float(y.item())
        elif hasattr(y, 'item'):
            y = float(y.item())
        else:
            y = float(y)
            
        serialized_coords.append([x, y])
    
    return serialized_coords


def gpu_accelerated_polygon_area(coords: List[List[float]]) -> float:
    if len(coords) < 3:
        return 0.0
    
    # convert coordinates to CUDA tensor for GPU acceleration 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    points = torch.tensor(coords, dtype=torch.float32, device=device)
    
    # fnp.sum(np.cross(coords[:-1], coords[1:]))
    # shoelace formula
    x = points[:, 0]
    y = points[:, 1] 

    # shift coordinates to get next point (with wraparound)
    x_next = torch.roll(x, shifts=-1, dims=0)  
    y_next = torch.roll(y, shifts=-1, dims=0)
    
    # cross product on device
    cross_product = x * y_next - x_next * y
    area = 0.5 * torch.abs(torch.sum(cross_product))
    
    # device->cpu
    return float(area.cpu().item())
