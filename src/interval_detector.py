from pathlib import Path
from typing import Dict, List, Any, Tuple
import json


class IntervalDetector:
    
    def __init__(self, 
                 min_interval_duration: float = 0.5,
                 max_gap_duration: float = 1.0,
                 confidence_threshold: str = "medium"):
 
        self.min_interval_duration = min_interval_duration
        self.max_gap_duration = max_gap_duration
        self.confidence_threshold = confidence_threshold
        
        self.confidence_levels = {
            'low': 1,
            'medium': 2,
            'high': 3
        }
    
    def load_point_detections(self, json_file: str) -> List[Dict]:

        with open(json_file, 'r') as f:
            data = json.load(f)
        
        return data
    
    def _passes_confidence_filter(self, confidence: str) -> bool:

        detection_level = self.confidence_levels.get(confidence.lower(), 0)
        threshold_level = self.confidence_levels.get(self.confidence_threshold.lower(), 2)
        
        return detection_level >= threshold_level
    
    def _create_detection_key(self, detection: Dict) -> str:

        obj_type = detection.get('object_type', 'unknown')
        action = detection.get('action', 'none')
        grid_cell = detection.get('grid_cell', 'unknown')
        
        if action in ['none', '', None]:
            action = 'stationary'
        
        return f"{obj_type}_{action}_{grid_cell}"
    
    def aggregate_to_intervals(self, point_detections: List[Dict]) -> List[Dict]:
   
        print("\nAggregating detections to intervals...")
        
        detection_groups = {}
        
        for frame_data in point_detections:
            frame_id = frame_data['frame_id']
            timestamp = frame_data['timestamp']
            detections = frame_data.get('detections', [])
            
            for detection in detections:
                confidence = detection.get('confidence', 'low')
                if not self._passes_confidence_filter(confidence):
                    continue
                
                key = self._create_detection_key(detection)
                
                if key not in detection_groups:
                    detection_groups[key] = []
                
                detection_groups[key].append({
                    'frame_id': frame_id,
                    'timestamp': timestamp,
                    'detection': detection
                })
        
        print(f"Found {len(detection_groups)} unique detection types")
        
        intervals = []
        interval_id = 0
        
        for key, group in detection_groups.items():
            group = sorted(group, key=lambda x: x['timestamp'])
            
            current_interval = None
            
            for item in group:
                timestamp = item['timestamp']
                frame_id = item['frame_id']
                detection = item['detection']
                
                if current_interval is None:
                    current_interval = {
                        'interval_id': f"I{interval_id:04d}",
                        'object_type': detection['object_type'],
                        'action': detection.get('action', 'stationary'),
                        'grid_cell': detection['grid_cell'],
                        'start_frame': frame_id,
                        'end_frame': frame_id,
                        'start_time': timestamp,
                        'end_time': timestamp,
                        'confidence': detection.get('confidence', 'low'),
                        'frame_count': 1
                    }
                else:
                    time_gap = timestamp - current_interval['end_time']
                    
                    if time_gap <= self.max_gap_duration:
                        current_interval['end_frame'] = frame_id
                        current_interval['end_time'] = timestamp
                        current_interval['frame_count'] += 1
                    else:
                        duration = current_interval['end_time'] - current_interval['start_time']
                        
                        if duration >= self.min_interval_duration:
                            current_interval['duration'] = round(duration, 2)
                            intervals.append(current_interval)
                            interval_id += 1
                        
                        current_interval = {
                            'interval_id': f"I{interval_id:04d}",
                            'object_type': detection['object_type'],
                            'action': detection.get('action', 'stationary'),
                            'grid_cell': detection['grid_cell'],
                            'start_frame': frame_id,
                            'end_frame': frame_id,
                            'start_time': timestamp,
                            'end_time': timestamp,
                            'confidence': detection.get('confidence', 'low'),
                            'frame_count': 1
                        }
            
            if current_interval is not None:
                duration = current_interval['end_time'] - current_interval['start_time']
                
                if duration >= self.min_interval_duration:
                    current_interval['duration'] = round(duration, 2)
                    intervals.append(current_interval)
                    interval_id += 1
        
        print(f"Created {len(intervals)} intervals")
        
        return intervals
    
    def print_interval_summary(self, intervals: List[Dict]):

        print("\nInterval Summary:")
        
        if not intervals:
            print("No intervals found")
            return
        
        by_type = {}
        for interval in intervals:
            obj_type = interval['object_type']
            if obj_type not in by_type:
                by_type[obj_type] = []
            by_type[obj_type].append(interval)
        
        for obj_type, obj_intervals in by_type.items():
            print(f"\n{obj_type.upper()} ({len(obj_intervals)} intervals):")
            
            for interval in obj_intervals[:5]:
                action = interval.get('action', 'stationary')
                grid = interval['grid_cell']
                duration = interval.get('duration', 0)
                start = interval['start_time']
                end = interval['end_time']
                
                if action and action != 'stationary':
                    print(f"  {interval['interval_id']}: {action} in {grid}")
                else:
                    print(f"  {interval['interval_id']}: in {grid}")
                
                print(f"    Time: {start:.2f}s -> {end:.2f}s ({duration:.2f}s)")
            
            if len(obj_intervals) > 5:
                print(f"  ... and {len(obj_intervals) - 5} more")
    
    def save_intervals(self, intervals: List[Dict], output_file: str):

        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(intervals, f, indent=2)
        
        print(f"Intervals saved: {output_file}")


def test_interval_detector():
    print("Interval Detector Test\n")
    
    results_file = "../results/gemini_analysis/gemini_analysis_results.json"
    
    if not Path(results_file).exists():
        print("No analysis results found")
        print("Run analyze_video_gemini.py first")
        return
    
    detector = IntervalDetector(
        min_interval_duration=0.5,
        max_gap_duration=1.0,
        confidence_threshold="medium"
    )
    
    print("Loading point detections...")
    point_detections = detector.load_point_detections(results_file)
    print(f"Loaded {len(point_detections)} frames\n")
    
    intervals = detector.aggregate_to_intervals(point_detections)
    
    detector.print_interval_summary(intervals)
    
    output_file = "../results/gemini_analysis/intervals_basic.json"
    detector.save_intervals(intervals, output_file)
    
    print("\nTest complete!")


if __name__ == "__main__":
    test_interval_detector()