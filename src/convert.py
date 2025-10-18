
from __future__ import annotations

import os
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union, Optional
from xml.dom import minidom
from dataclasses import dataclass

# SVG parsing utility functions 
# I copied it from raw implementation
def get_points(element):
    pol = next(p for p in element.childNodes if p.nodeName == "polygon")
    points = pol.getAttribute("points").split(' ')
    points = points[:-1]  # remove empty last element
    
    X, Y = np.array([]), np.array([])
    for point_str in points:
        x, y = point_str.split(',')
        X = np.append(X, np.round(float(x)))
        Y = np.append(Y, np.round(float(y)))
    
    return X, Y


def get_polygon(element):
    from skimage.draw import polygon
    
    X, Y = get_points(element)
    rr, cc = polygon(X, Y)  # get filled polygon pixels
    return rr, cc


class Converter:
    """
    Convert SVG based CubiCasa5k annotated samples into images associated with polygon coordinates.
    """
    ROOM_MAPPING = {
        "Alcove": 11, "Attic": 11, "Ballroom": 11, "Bar": 11, "Basement": 11,
        "Bath": 6, "Bedroom": 5, "CarPort": 10, "Church": 11, "Closet": 9,
        "ConferenceRoom": 11, "Conservatory": 11, "Counter": 11, "Den": 11,
        "Dining": 4, "DraughtLobby": 7, "DressingRoom": 9, "EatingArea": 4,
        "Elevated": 11, "Elevator": 11, "Entry": 7, "ExerciseRoom": 11,
        "Garage": 10, "Garbage": 11, "Hall": 11, "HallWay": 7, "HotTub": 11,
        "Kitchen": 3, "Library": 11, "LivingRoom": 4, "Loft": 11, "Lounge": 4,
        "MediaRoom": 11, "MeetingRoom": 11, "Museum": 11, "Nook": 11,
        "Office": 11, "OpenToBelow": 11, "Outdoor": 1, "Pantry": 11,
        "Reception": 11, "RecreationRoom": 11, "RetailSpace": 11, "Room": 11,
        "Sanctuary": 11, "Sauna": 6, "ServiceRoom": 11, "ServingArea": 11,
        "Skylights": 11, "Stable": 11, "Stage": 11, "StairWell": 11,
        "Storage": 9, "SunRoom": 11, "SwimmingPool": 11, "TechnicalRoom": 11,
        "Theatre": 11, "Undefined": 11, "UserDefined": 11, "Utility": 11,
        "Wall": 2, "Railing": 8, "Background": 0
    }
     
    ICON_MAPPING = {
        "Window": 1, "Door": 2, "Closet": 3, "ClosetRound": 3, "ClosetTriangle": 3,
        "CoatCloset": 3, "CoatRack": 3, "CounterTop": 3, "Housing": 3,
        "ElectricalAppliance": 4, "WoodStove": 4, "GasStove": 4, "Toilet": 5,
        "Urinal": 5, "SideSink": 6, "Sink": 6, "RoundSink": 6, "CornerSink": 6,
        "DoubleSink": 6, "DoubleSinkRight": 6, "WaterTap": 6, "SaunaBenchHigh": 7,
        "SaunaBenchLow": 7, "SaunaBenchMid": 7, "SaunaBench": 7, "Fireplace": 8,
        "FireplaceCorner": 8, "FireplaceRound": 8, "PlaceForFireplace": 8,
        "PlaceForFireplaceCorner": 8, "PlaceForFireplaceRound": 8, "Bathtub": 9,
        "BathtubRound": 9, "Chimney": 10, "Misc": 11
    }

    def __init__(self, data_folder: str, data_file: str, break_num: Optional[int] = None):
        self.data_folder = Path(data_folder)
        self.data_file = data_file
        self.break_num = break_num
        
        # load the sample paths from the split file
        split_file_path = self.data_folder / data_file
        if not split_file_path.exists():
            raise FileNotFoundError(f"Split file not found: {split_file_path}")
            
        with open(split_file_path, 'r') as f:
            self.sample_paths = [line.strip() for line in f if line.strip()]
            
        if self.break_num is not None:
            self.sample_paths = self.sample_paths[:self.break_num]
        """
        Nothing compute intensive, torch Dataloader init expected here, should become 
        a class attribute, built from the intialized 'FloorplanSVG' dataset.
        """


    def __iter__(self):
        """Make object iterable"""
        return self


    def __len__(self) -> int:
        """Required method for downstream, progress bar in main.py"""
        return len(self.sample_paths)
    

    
    def __next__(self) -> AnnotatedSample:
        if not hasattr(self, '_iter_index'):
            self._iter_index = 0
            
        if self._iter_index >= len(self.sample_paths):
            raise StopIteration
            
        sample = self._process_sample(self._iter_index)
        self._iter_index += 1
        return sample
    
    def _process_sample(self, index: int) -> AnnotatedSample:
        sample_path = self.sample_paths[index]
        # remove leading slash if present for path
        if sample_path.startswith('/'):
            sample_path = sample_path[1:]
            
        full_sample_path = self.data_folder / sample_path
        svg_path = full_sample_path / "model.svg"
        
        if not svg_path.exists():
            raise FileNotFoundError(f"SVG file not found: {svg_path}")
        
        sample = AnnotatedSample(
            image_path=sample_path + "/",
            rooms=[],
            walls=[],  
            icons=[]
        )
        
        # parse the SVG file using minidom
        try:
            svg = minidom.parse(str(svg_path))
        except Exception as e:
            print(f"# hmm failed to parse {svg_path}: {e}")
            return sample  # return empty sample on parse failure
            
        # extract polygons from different element types
        self._extract_walls(svg, sample)
        self._extract_rooms(svg, sample) 
        self._extract_icons(svg, sample)
        
        return sample
        
    def _extract_walls(self, svg: minidom.Document, sample: AnnotatedSample):
        for element in svg.getElementsByTagName('g'):
            element_id = element.getAttribute("id")
            
            if element_id == "Wall":
                try:
                    X, Y = get_points(element)
                    # convert to list of [x, y] coordinates for JSON
                    polygon_coords = [[float(x), float(y)] for x, y in zip(X, Y)]
                    if len(polygon_coords) >= 3:
                        sample.add_wall(class_id=2, polygon_coords=polygon_coords)  # Wall class_id = 2
                except Exception as e:
                    continue
                    
            elif element_id == "Railing":
                try:
                    X, Y = get_points(element)
                    polygon_coords = [[float(x), float(y)] for x, y in zip(X, Y)]
                    if len(polygon_coords) >= 3:
                        sample.add_wall(class_id=8, polygon_coords=polygon_coords)  # Railing class_id = 8
                except Exception as e:
                    continue


    def _extract_rooms(self, svg: minidom.Document, sample: AnnotatedSample):
        # room_count = 0
        # skipped_small_rooms = 0
        # min_area_threshold = 100.0
        
        for element in svg.getElementsByTagName('g'):
            element_class = element.getAttribute("class")
            
            if "Space " in element_class:
                try:  
                    room_type = element_class.replace('Space ', '').split(' ')[0]
                    #print(f"room_type: {room_type}")
                    class_id = self.ROOM_MAPPING.get(room_type, self.ROOM_MAPPING["Undefined"])
                    #print(f"mapped to class_id: {class_id}")

                    rr, cc = get_polygon(element)
                    if len(rr) > 0 and len(cc) > 0:
                        X, Y = get_points(element)
                        exterior = [[float(x), float(y)] for x, y in zip(X, Y)]
                        
                        # area_check = 0.5 * abs(sum(X[i]*Y[i+1] - X[i+1]*Y[i] for i in range(-1, len(X)-1)))
                        # if area_check < min_area_threshold:
                        #     skipped_small_rooms += 1
                        #     continue
                        # room_count += 1
                        
                        if len(exterior) >= 3:
                            sample.add_room(class_id=class_id, exterior=exterior, interiors=[])
                            
                except Exception as e:
                    continue
    
    def _extract_icons(self, svg: minidom.Document, sample: AnnotatedSample):
        for element in svg.getElementsByTagName('g'):
            element_id = element.getAttribute("id")
            element_class = element.getAttribute("class")
            
            if element_id in ["Window", "Door"]:
                try:
                    X, Y = get_points(element)
                    polygon_coords = [[float(x), float(y)] for x, y in zip(X, Y)]
                    if len(polygon_coords) >= 3:
                        class_id = 1 if element_id == "Window" else 2
                        sample.add_icon(class_id=class_id, polygon_coords=polygon_coords)
                except Exception as e:
                    continue
            
            elif "FixedFurniture " in element_class:
                try:
                    name_list = element_class.split(" ")
                    if len(name_list) > 1:
                        icon_type = name_list[1]
                        # icon_variants = {"Sink": ["Sink", "RoundSink", "CornerSink", "DoubleSink"], "Closet": ["Closet", "ClosetRound", "ClosetTriangle", "CoatCloset"]}
                        
                        # base_type = icon_type

                        # for base, variants in icon_variants.items():
                        #     if icon_type in variants:
                        #         base_type = base
                        #         break

                        class_id = self.ICON_MAPPING.get(icon_type, self.ICON_MAPPING["Misc"])

                        X, Y = get_points(element)
                        polygon_coords = [[float(x), float(y)] for x, y in zip(X, Y)]
                        if len(polygon_coords) >= 3:
                            sample.add_icon(class_id=class_id, polygon_coords=polygon_coords)
                            
                except Exception as e:
                    continue 

@dataclass
class AnnotatedSample:
    image_path: str
    rooms: List[Dict[str, Any]]
    walls: List[Dict[str, Any]]
    icons: List[Dict[str, Any]]
            """
    Just attribute assignment, expect: 
        image_tensor: 
        folder: 
        polygons: polygons for icons & walls 
        types:    corresponding class labels for icons & walls should have same length as polygons
        room_polygons: room polygons
        room_types:    class for polygons should have same len gth as polygons
    """

    def add_room(self, class_id: int, exterior: List[List[float]], interiors: Optional[List[List[List[float]]]] = None):
        if interiors is None:
            interiors = []
        
        polygon_coords = [{
            "exterior": exterior,
            "interiors": interiors
        }]
        
        self.rooms.append({
            "class_id": class_id,
            "polygon_coords": polygon_coords
        })

    def add_wall(self, class_id: int, polygon_coords: List[List[float]]):
        self.walls.append({
            "class_id": class_id,
            "polygon_coords": polygon_coords
        })

    def add_icon(self, class_id: int, polygon_coords: List[List[float]]):
        self.icons.append({
            "class_id": class_id,
            "polygon_coords": polygon_coords
        })