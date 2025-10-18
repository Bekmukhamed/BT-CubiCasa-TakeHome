

import cv2 
import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import torch
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import json

"""
OPTIONAL: put any ad-hoc drawing or visualization helpers here.
Not required for grading. Do NOT import this from core modules.
"""


ROOM_COLORS = {
    1: (255, 200, 100),
    3: (100, 255, 100),  
    4: (100, 100, 255),
    5: (255, 100, 255),
    6: (100, 255, 255),
    7: (255, 255, 100),
    9: (200, 100, 255),
    10: (255, 150, 50),
    11: (150, 150, 150),
}

WALL_COLOR = (50, 50, 50)
ICON_COLOR = (255, 0, 0)


def build_icons_and_cls_to_draw(sample:AnnotatedSample):
    """
    Takes AnnotatedSample and rebuilds walls and icons for easy drawing with opencv.
    RECOMMENDED as schema for walls and icons as slightly differs, from walls.
    """

    from src.convert import AnnotatedSample
    if not isinstance(sample, AnnotatedSample):
        raise ValueError("Expected AnnotatedSample object")
    
    # convert all polygons to GPU tensors for faster processing
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    processed_data = {
        'rooms': [],
        'walls': [], 
        'icons': [],
        'device': device
    }
    
    # processing rooms
    for room in sample.rooms:
        class_id = room['class_id']
        color = ROOM_COLORS.get(class_id, (128, 128, 128))
        
        for poly_coord in room['polygon_coords']:
            # print(f"room {class_id}: {len(poly_coord['exterior'])} vertices")
            exterior = torch.tensor(poly_coord['exterior'], dtype=torch.float32, device=device)
            interiors = [torch.tensor(interior, dtype=torch.float32, device=device) 
                        for interior in poly_coord['interiors']]
            # # print(f"converted {len(interiors)} interior polygons")
            
            processed_data['rooms'].append({
                'class_id': class_id,
                'exterior': exterior,
                'interiors': interiors, 
                'color': color
            })
    
    
    # walls
    for wall in sample.walls:
        coords = torch.tensor(wall['polygon_coords'], dtype=torch.float32, device=device)
        processed_data['walls'].append({
            'class_id': wall['class_id'],
            'coords': coords,
            'color': WALL_COLOR
        })
    
    # icons
    for icon in sample.icons:
        coords = torch.tensor(icon['polygon_coords'], dtype=torch.float32, device=device)
        processed_data['icons'].append({
            'class_id': icon['class_id'],
            'coords': coords,
            'color': ICON_COLOR
        })
    
    return processed_data


def gpu_render_floorplan(processed_data: Dict, image_size: Tuple[int, int] = (1500, 1500)) -> np.ndarray:
    """
    Gpu acceleration with cuda for rendering floorplans
    """
    device = processed_data['device']
    height, width = image_size
    
    # create image tensor on device
    image = torch.zeros((height, width, 3), dtype=torch.uint8, device=device)
    # print(f"rendering on {device} with size {image_size}")
    

    
    # render rooms
    for room in processed_data['rooms']:
        exterior = room['exterior']
        color = torch.tensor(room['color'], dtype=torch.uint8, device=device)
        
        # polygon filling
        mask = _gpu_polygon_mask(exterior, height, width, device)
        
        # interior handlins with subtracting them from the mask
        for interior in room['interiors']:
            interior_mask = _gpu_polygon_mask(interior, height, width, device)
            mask = mask & ~interior_mask
            
        image[mask] = color
    



    # renderend walls
    for wall in processed_data['walls']:
        coords = wall['coords']  
        color = torch.tensor(wall['color'], dtype=torch.uint8, device=device)
        
        mask = _gpu_polygon_mask(coords, height, width, device)
        image[mask] = color
    
    # rendered icons
    for icon in processed_data['icons']:
        coords = icon['coords']
        color = torch.tensor(icon['color'], dtype=torch.uint8, device=device)
        
        mask = _gpu_polygon_mask(coords, height, width, device)
        image[mask] = color
    
    # converting back to host numpy array
    return image.cpu().numpy()


def _gpu_polygon_mask(coords: torch.Tensor, height: int, width: int, device) -> torch.Tensor:
    """
    Gpu accelearion for polygon rasterization with parallel point-in-polygon tests
    """
    if len(coords) < 3:
        return torch.zeros((height, width), dtype=torch.bool, device=device)
    
    # create coordinate grids on device
    y_coords = torch.arange(height, device=device).float()[:, None]
    x_coords = torch.arange(width, device=device).float()[None, :]
    
    # broadcast to create full coordinate matrices
    y_grid = y_coords.expand(height, width)
    x_grid = x_coords.expand(height, width)
    
    # point-in-polygon test using ray casting algorithm on GPU
    mask = torch.zeros((height, width), dtype=torch.bool, device=device)
    
    # vectorized ray casting from each pixel to the right
    num_vertices = coords.shape[0]
    for i in range(num_vertices):
        j = (i + 1) % num_vertices
        
        # edge coordinates  
        xi, yi = coords[i, 0], coords[i, 1]
        xj, yj = coords[j, 0], coords[j, 1]
        
  
        cond1 = ((yi > y_grid) != (yj > y_grid))
        cond2 = (x_grid < (xj - xi) * (y_grid - yi) / (yj - yi + 1e-10) + xi)
        # print(f"processing edge {i}: {torch.sum(cond1 & cond2)} intersections")
        
        # XOR operation: flip mask where both conditions are true
        mask = mask ^ (cond1 & cond2)
    
    return mask


def add_outside_legend(ax, processed_data, *args, **kwargs):
    legend_elements = []
    
    # add room type legend entries
    room_types = set()
    for room in processed_data['rooms']:
        room_types.add(room['class_id'])
    
    room_names = {
        1: "Outdoor", 3: "Kitchen", 4: "Living/Dining", 5: "Bedroom", 
        6: "Bath", 7: "Entry/Hall", 9: "Storage", 10: "Garage", 11: "Other"
    }
    
    for class_id in sorted(room_types):
        color = ROOM_COLORS.get(class_id, (128, 128, 128))
        # color normalization 0-1 for matplotlib
        color_norm = tuple(c / 255.0 for c in color)
        name = room_names.get(class_id, f"Room {class_id}")
        legend_elements.append(Patch(facecolor=color_norm, label=name))
    
    # wall legend
    if processed_data['walls']:
        wall_color_norm = tuple(c / 255.0 for c in WALL_COLOR)
        legend_elements.append(Patch(facecolor=wall_color_norm, label="Walls"))
    
    # icon legend  
    if processed_data['icons']:
        icon_color_norm = tuple(c / 255.0 for c in ICON_COLOR)
        legend_elements.append(Patch(facecolor=icon_color_norm, label="Icons"))
    
    # legend outside plot area
    ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    return legend_elements


def visualize_sample(sample, save_path: Optional[str] = None, show_plot: bool = True):
    from src.convert import AnnotatedSample
    
    print(f"# visualizing sample: {sample.image_path}")
    print(f"# rooms: {len(sample.rooms)}, walls: {len(sample.walls)}, icons: {len(sample.icons)}")

    processed_data = build_icons_and_cls_to_draw(sample)
    
    print("# rendering with GPU acceleration...")
    rendered_image = gpu_render_floorplan(processed_data, image_size=(1000, 1000))
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(rendered_image, origin='upper')
    ax.set_title(f"Floorplan: {sample.image_path}", fontsize=14)
    ax.axis('off')
    
    add_outside_legend(ax, processed_data)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"# saved visualization to {save_path}")
    
    if show_plot:
        plt.show()
    
    return fig, rendered_image


def add_visualization_method():
    from src.convert import AnnotatedSample
    
    def visualize(self, save_path: Optional[str] = None, show_plot: bool = True):
        return visualize_sample(self, save_path, show_plot)
    
    # monkey patch the method
    AnnotatedSample.visualize = visualize



#