from pathlib import Path
from typing import Dict, List, Any, Tuple
import json
from collections import defaultdict


class ErrorCorrector:    
    def __init__(self,
                 min_frame_threshold: int = 1,
                 confidence_boost_threshold: int = 3,
                 max_occlusion_gap: int = 2):

        self.min_frame_threshold = min_frame_threshold
        self.confidence_boost_threshold = confidence_boost_threshold
        self.max_occlusion_gap = max_occlusion_gap
    
    def filter_noise(self, intervals: List[Dict]) -> List[Dict]:
        """Remove intervals that appear in too few frames."""
        print("\nFiltering noise...")
        
        filtered = []
        removed = []
        
        for interval in intervals:
            frame_count = interval.get('frame_count', 1)
            
            if frame_count >= self.min_frame_threshold:
                filtered.append(interval)
            else:
                removed.append(interval)
        
        print(f"Kept: {len(filtered)} | Removed: {len(removed)}")
        
        return filtered
    
    def boost_confidence(self, intervals: List[Dict]) -> List[Dict]:
        print("Boosting confidence...")
        
        confidence_map = {'low': 1, 'medium': 2, 'high': 3}
        reverse_map = {1: 'low', 2: 'medium', 3: 'high'}
        
        boosted_count = 0
        
        for interval in intervals:
            frame_count = interval.get('frame_count', 1)
            current_conf = interval.get('confidence', 'low')
            current_level = confidence_map.get(current_conf, 1)
            
            if frame_count >= self.confidence_boost_threshold:
                new_level = min(current_level + 1, 3)
                
                if new_level > current_level:
                    interval['confidence'] = reverse_map[new_level]
                    interval['confidence_boosted'] = True
                    boosted_count += 1
        
        print(f"Boosted: {boosted_count} intervals")
        
        return intervals
    
    def detect_occlusions(self, point_detections: List[Dict]) -> Dict[str, List[Tuple[int, int]]]:
        print("Detecting occlusions...")
        
        object_appearances = defaultdict(list)
        
        for frame_data in point_detections:
            frame_id = frame_data['frame_id']
            detections = frame_data.get('detections', [])
            
            for det in detections:
                obj_type = det.get('object_type', 'unknown')
                grid = det.get('grid_cell', 'unknown')
                key = f"{obj_type}_{grid}"
                
                object_appearances[key].append(frame_id)
        
        occlusions = {}
        occlusion_count = 0
        
        for key, frames in object_appearances.items():
            if len(frames) < 2:
                continue
            
            frames = sorted(frames)
            gaps = []
            
            for i in range(len(frames) - 1):
                gap_size = frames[i+1] - frames[i] - 1
                
                if 0 < gap_size <= self.max_occlusion_gap:
                    gaps.append((frames[i], frames[i+1]))
                    occlusion_count += 1
            
            if gaps:
                occlusions[key] = gaps
        
        print(f"Occlusions found: {occlusion_count}")
        
        return occlusions
    
    def fill_occlusion_gaps(self, intervals: List[Dict], occlusions: Dict) -> List[Dict]:
        if not occlusions:
            print("No occlusion gaps to fill")
            return intervals
        
        print("Filling occlusion gaps...")
        
        filled_count = 0
        
        interval_groups = defaultdict(list)
        for interval in intervals:
            obj_type = interval['object_type']
            grid = interval['grid_cell']
            key = f"{obj_type}_{grid}"
            interval_groups[key].append(interval)
        
        merged_intervals = []
        
        for key, group in interval_groups.items():
            if len(group) < 2:
                merged_intervals.extend(group)
                continue
            
            group = sorted(group, key=lambda x: x['start_time'])
            
            merged = [group[0]]
            
            for i in range(1, len(group)):
                current = group[i]
                previous = merged[-1]
                
                gap_frames = current['start_frame'] - previous['end_frame'] - 1
                
                if 0 < gap_frames <= self.max_occlusion_gap:
                    previous['end_frame'] = current['end_frame']
                    previous['end_time'] = current['end_time']
                    previous['duration'] = round(previous['end_time'] - previous['start_time'], 2)
                    previous['frame_count'] += current['frame_count']
                    previous['occlusion_filled'] = True
                    filled_count += 1
                else:
                    merged.append(current)
            
            merged_intervals.extend(merged)
        
        print(f"Intervals merged: {filled_count}")
        
        return merged_intervals
    
    def apply_all_corrections(self, 
                             intervals: List[Dict], 
                             point_detections: List[Dict] = None) -> List[Dict]:
        print("\nApplying error corrections...")
        
        intervals = self.filter_noise(intervals)
        intervals = self.boost_confidence(intervals)
        
        if point_detections:
            occlusions = self.detect_occlusions(point_detections)
            intervals = self.fill_occlusion_gaps(intervals, occlusions)
        
        print(f"Final interval count: {len(intervals)}\n")
        
        return intervals


def test_error_corrector():
    print("Error Corrector Test\n")
    
    intervals_file = "../results/gemini_analysis/intervals_basic.json"
    points_file = "../results/gemini_analysis/gemini_analysis_results.json"
    
    if not Path(intervals_file).exists():
        print("No intervals found. Run interval_detector.py first!")
        return
    
    print("Loading data...")
    with open(intervals_file, 'r') as f:
        intervals = json.load(f)
    
    point_detections = None
    if Path(points_file).exists():
        with open(points_file, 'r') as f:
            point_detections = json.load(f)
    
    print(f"Loaded {len(intervals)} intervals\n")
    
    corrector = ErrorCorrector(
        min_frame_threshold=1,
        confidence_boost_threshold=3,
        max_occlusion_gap=2
    )
    
    corrected_intervals = corrector.apply_all_corrections(
        intervals=intervals,
        point_detections=point_detections
    )
    
    output_file = "../results/gemini_analysis/intervals_corrected.json"
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(corrected_intervals, f, indent=2)
    
    print(f"Corrected intervals saved: {output_file}")
    print("Test complete!")


if __name__ == "__main__":
    test_error_corrector()