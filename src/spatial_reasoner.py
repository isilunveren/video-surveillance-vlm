from pathlib import Path
from typing import Dict, List, Any, Tuple
import json


class ISEQLSpatialReasoner:
    
    def __init__(self, grid_size: Tuple[int, int] = (3, 3)):
        self.grid_size = grid_size
        self.grid_labels = self._generate_grid_labels()
    
    def _generate_grid_labels(self) -> List[List[str]]:
        rows, cols = self.grid_size
        row_letters = [chr(65 + i) for i in range(rows)]
        
        labels = []
        for row_letter in row_letters:
            row_labels = [f"{row_letter}{col+1}" for col in range(cols)]
            labels.append(row_labels)
        
        return labels
    
    def _get_grid_coordinates(self, grid_label: str) -> Tuple[int, int]:
        row_letter = grid_label[0]
        col_number = int(grid_label[1:])
        
        row_idx = ord(row_letter) - 65
        col_idx = col_number - 1
        
        return (row_idx, col_idx)
    
    def calculate_grid_distance(self, label1: str, label2: str) -> int:
        row1, col1 = self._get_grid_coordinates(label1)
        row2, col2 = self._get_grid_coordinates(label2)
        
        return abs(row1 - row2) + abs(col1 - col2)
    
    def are_adjacent(self, label1: str, label2: str) -> bool:

        row1, col1 = self._get_grid_coordinates(label1)
        row2, col2 = self._get_grid_coordinates(label2)
        
        row_diff = abs(row1 - row2)
        col_diff = abs(col1 - col2)
        
        return row_diff <= 1 and col_diff <= 1
    
    def get_spatial_relation(self, label1: str, label2: str) -> str:
        if label1 == label2:
            return "same"
        
        distance = self.calculate_grid_distance(label1, label2)
        
        if distance == 1:
            return "adjacent"
        elif distance == 2:
            return "near"
        else:
            return "far"
    
    def find_temporal_overlap(self, interval1: Dict, interval2: Dict) -> Tuple[bool, float]:

        start1 = interval1['start_time']
        end1 = interval1['end_time']
        start2 = interval2['start_time']
        end2 = interval2['end_time']
        
        overlap_start = max(start1, start2)
        overlap_end = min(end1, end2)
        
        if overlap_start < overlap_end:
            overlap_duration = overlap_end - overlap_start
            return (True, overlap_duration)
        else:
            return (False, 0.0)
    
    def detect_spatial_relationships(self, intervals: List[Dict]) -> List[Dict]:

        print("\nDetecting spatial relationships...")
        
        relationships_found = 0
        
        for i, interval1 in enumerate(intervals):
            spatial_relations = []
            
            for j, interval2 in enumerate(intervals):
                if i == j:
                    continue
                
                overlaps, overlap_duration = self.find_temporal_overlap(interval1, interval2)
                
                if not overlaps:
                    continue
                
                grid1 = interval1['grid_cell']
                grid2 = interval2['grid_cell']
                
                spatial_relation = self.get_spatial_relation(grid1, grid2)
                distance = self.calculate_grid_distance(grid1, grid2)
                
                relationship = {
                    'target_interval_id': interval2['interval_id'],
                    'target_object_type': interval2['object_type'],
                    'target_action': interval2.get('action', 'stationary'),
                    'target_grid_cell': grid2,
                    'spatial_relation': spatial_relation,
                    'grid_distance': distance,
                    'temporal_overlap': round(overlap_duration, 2)
                }
                
                spatial_relations.append(relationship)
                relationships_found += 1
            
            interval1['spatial_relationships'] = spatial_relations
        
        print(f"Found {relationships_found} spatial relationships between {len(intervals)} intervals")
        
        return intervals
    
    def create_human_readable_relations(self, intervals: List[Dict]) -> List[str]:

        descriptions = []
        
        for interval in intervals:
            obj_type = interval['object_type']
            action = interval.get('action', 'stationary')
            grid = interval['grid_cell']
            start = interval['start_time']
            end = interval['end_time']
            
            if action and action != 'stationary':
                base = f"{obj_type} {action} in {grid}"
            else:
                base = f"{obj_type} in {grid}"
            
            desc = f"[{start:.1f}s-{end:.1f}s] {base}"
            
            relations = interval.get('spatial_relationships', [])
            if relations:
                desc += " ("
                rel_texts = []
                for rel in relations:
                    spatial = rel['spatial_relation']
                    target_obj = rel['target_object_type']
                    
                    if spatial == "same":
                        rel_texts.append(f"with {target_obj}")
                    elif spatial in ["adjacent", "near"]:
                        rel_texts.append(f"{spatial} {target_obj}")
                
                desc += ", ".join(rel_texts[:2])
                if len(rel_texts) > 2:
                    desc += f" +{len(rel_texts)-2} more"
                desc += ")"
            
            descriptions.append(desc)
        
        return descriptions
    
    def print_spatial_summary(self, intervals: List[Dict]):
        descriptions = self.create_human_readable_relations(intervals)
        
        for desc in descriptions:
            print(f"  {desc}")
        
        print()
    
    def save_intervals_with_spatial(self, intervals: List[Dict], output_file: str):
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(intervals, f, indent=2)
        
        print(f"Intervals with spatial relationships saved: {output_file}")


def test_spatial_reasoner():
    
    intervals_file = "../results/gemini_analysis/intervals_basic.json"
    
    if not Path(intervals_file).exists():
        print("No intervals found")
        print("Run interval_detector.py first")
        return
    
    print("Loading intervals...")
    with open(intervals_file, 'r') as f:
        intervals = json.load(f)
    
    print(f"Loaded {len(intervals)} intervals\n")
    
    reasoner = ISEQLSpatialReasoner(grid_size=(3, 3))
    
    intervals_with_spatial = reasoner.detect_spatial_relationships(intervals)
    
    reasoner.print_spatial_summary(intervals_with_spatial)
    
    output_file = "../results/gemini_analysis/intervals_with_spatial.json"
    reasoner.save_intervals_with_spatial(intervals_with_spatial, output_file)
    
    print("Test complete!")


if __name__ == "__main__":
    test_spatial_reasoner()