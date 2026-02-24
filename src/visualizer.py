import cv2
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np


class Visualizer:
    def __init__(self, grid_size: Tuple[int, int] = (3, 3)):
        self.grid_size = grid_size
        self.colors = {
            'person': (0, 255, 0),
            'dog': (255, 150, 0),
            'car': (0, 0, 255),
            'default': (255, 255, 0)
        }
    
    def _get_color(self, object_type: str) -> Tuple[int, int, int]:
        return self.colors.get(object_type.lower(), self.colors['default'])
    
    def _draw_grid_with_label(self, frame: np.ndarray, with_labels: bool = True) -> np.ndarray:
        annotated = frame.copy()
        height, width = frame.shape[:2]
        
        rows, cols = self.grid_size
        cell_height = height // rows
        cell_width = width // cols
        
        for i in range(1, cols):
            x = i * cell_width
            cv2.line(annotated, (x, 0), (x, height), (0, 255, 0), 2)
        
        for i in range(1, rows):
            y = i * cell_height
            cv2.line(annotated, (0, y), (width, y), (0, 255, 0), 2)
        
        if with_labels:
            row_letters = [chr(65 + i) for i in range(rows)]
            for i in range(rows):
                for j in range(cols):
                    label = f"{row_letters[i]}{j+1}"
                    x = j * cell_width + 10
                    y = i * cell_height + 30
                    
                    cv2.rectangle(annotated, (x-5, y-25), (x+50, y+5), (0, 0, 0), -1)
                    cv2.putText(annotated, label, (x, y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return annotated
    
    def create_annotated_video(self,
                              video_path: str,
                              point_detections: List[Dict],
                              intervals: List[Dict],
                              output_path: str,
                              sample_rate: int = 30):

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Creating annotated video...")
        print(f"Input: {width}x{height}, {fps} fps, {total_frames} frames")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        detections_by_frame = {}
        for frame_data in point_detections:
            frame_id = frame_data['frame_id']
            actual_frame = frame_id * sample_rate
            detections_by_frame[actual_frame] = frame_data.get('detections', [])
        
        print("Processing frames...")
        processed_count = 0
        annotated_count = 0
        
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            annotated = self._draw_grid_with_label(frame, with_labels=True)
            
            if frame_num in detections_by_frame:
                detections = detections_by_frame[frame_num]
                timestamp = frame_num / fps
                
                for det in detections:
                    obj_type = det.get('object_type', 'unknown')
                    action = det.get('action', '')
                    grid_cell = det.get('grid_cell', '')
                    confidence = det.get('confidence', 'low')
                    
                    color = self._get_color(obj_type)
                    
                    if action and action != 'none':
                        label = f"{obj_type} {action}"
                    else:
                        label = obj_type
                    
                    label += f" ({grid_cell})"
                    
                    y_pos = 60 + annotated_count * 35
                    
                    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    cv2.rectangle(annotated, 
                                (10, y_pos - 25), 
                                (20 + text_size[0], y_pos + 5),
                                (0, 0, 0), -1)
                    
                    cv2.putText(annotated, label, (15, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    annotated_count += 1
                
                time_label = f"Time: {timestamp:.2f}s"
                cv2.rectangle(annotated, (width-150, 10), (width-10, 45), (0, 0, 0), -1)
                cv2.putText(annotated, time_label, (width-140, 35),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                annotated_count = 0
            
            out.write(annotated)
            processed_count += 1
            
            if processed_count % 30 == 0:
                print(f"  Processed {processed_count}/{total_frames} frames...", end='\r')
            
            frame_num += 1
        
        cap.release()
        out.release()
        
        print(f"\nAnnotated video created: {output_path}")
        print(f"Frames processed: {processed_count}, Duration: {processed_count/fps:.1f}s\n")
    
    def create_timeline_visualization(self,
                                     intervals: List[Dict],
                                     output_path: str,
                                     width: int = 1200,
                                     height: int = 600):
        canvas = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        if not intervals:
            print("No intervals to visualize")
            return
        
        min_time = min(i['start_time'] for i in intervals)
        max_time = max(i['end_time'] for i in intervals)
        time_range = max_time - min_time
        
        if time_range == 0:
            time_range = 1
        
        margin = 100
        plot_width = width - 2 * margin
        plot_height = height - 2 * margin
        
        by_type = {}
        for interval in intervals:
            obj_type = interval['object_type']
            if obj_type not in by_type:
                by_type[obj_type] = []
            by_type[obj_type].append(interval)
        
        num_types = len(by_type)
        row_height = plot_height // max(num_types, 1)
        
        cv2.putText(canvas, "Detection Timeline", (width//2 - 100, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        
        row = 0
        for obj_type, obj_intervals in by_type.items():
            y_center = margin + row * row_height + row_height // 2
            
            cv2.putText(canvas, obj_type.upper(), (20, y_center + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            cv2.line(canvas, (margin, y_center), (width - margin, y_center),
                    (200, 200, 200), 1)
            
            color = self._get_color(obj_type)
            
            for interval in obj_intervals:
                start = interval['start_time']
                end = interval['end_time']
                
                x1 = int(margin + (start - min_time) / time_range * plot_width)
                x2 = int(margin + (end - min_time) / time_range * plot_width)
                
                cv2.rectangle(canvas, (x1, y_center - 15), (x2, y_center + 15),
                            color, -1)
                cv2.rectangle(canvas, (x1, y_center - 15), (x2, y_center + 15),
                            (0, 0, 0), 2)
                
                if x2 - x1 > 50:
                    action = interval.get('action', '')
                    if action and action != 'stationary':
                        label = action[:4]
                        cv2.putText(canvas, label, (x1 + 5, y_center + 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            row += 1
        
        num_ticks = 10
        for i in range(num_ticks + 1):
            t = min_time + (i / num_ticks) * time_range
            x = margin + int((i / num_ticks) * plot_width)
            
            cv2.line(canvas, (x, height - margin), (x, height - margin + 10),
                    (0, 0, 0), 2)
            cv2.putText(canvas, f"{t:.1f}s", (x - 20, height - margin + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        cv2.imwrite(output_path, canvas)
        print(f"Timeline chart saved: {output_path}\n")
    
    def create_grid_heatmap(self,
                           intervals: List[Dict],
                           output_path: str,
                           size: int = 600):

        rows, cols = self.grid_size
        activity_count = np.zeros((rows, cols))
        
        for interval in intervals:
            grid_cell = interval['grid_cell']
            row_letter = grid_cell[0]
            col_number = int(grid_cell[1:])
            
            row_idx = ord(row_letter) - 65
            col_idx = col_number - 1
            
            duration = interval.get('duration', 0)
            activity_count[row_idx, col_idx] += duration
        
        max_activity = activity_count.max()
        if max_activity > 0:
            activity_norm = activity_count / max_activity
        else:
            activity_norm = activity_count
        
        cell_size = size // max(rows, cols)
        canvas = np.ones((rows * cell_size, cols * cell_size, 3), dtype=np.uint8) * 255
        
        for i in range(rows):
            for j in range(cols):
                intensity = activity_norm[i, j]
                color = (int(255 * (1 - intensity)), int(255 * (1 - intensity)), 255)
                
                x1 = j * cell_size
                y1 = i * cell_size
                x2 = (j + 1) * cell_size
                y2 = (i + 1) * cell_size
                
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), 2)
                
                row_letter = chr(65 + i)
                label = f"{row_letter}{j+1}"
                cv2.putText(canvas, label, (x1 + 10, y1 + 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
                
                count = activity_count[i, j]
                if count > 0:
                    cv2.putText(canvas, f"{count:.1f}s", (x1 + 10, y1 + 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        cv2.imwrite(output_path, canvas)
        print(f"Grid heatmap saved: {output_path}\n")


def test_visualizer():
    intervals_file = "../results/gemini_analysis/intervals_corrected.json"
    points_file = "../results/gemini_analysis/gemini_analysis_results.json"
    video_file = "../data/videos/test_video.mp4"
    
    if not Path(intervals_file).exists():
        print("No corrected intervals found. Run error_corrector.py first")
        return
    
    print("Loading data...")
    with open(intervals_file, 'r') as f:
        intervals = json.load(f)
    
    with open(points_file, 'r') as f:
        point_detections = json.load(f)
    
    print(f"Loaded {len(intervals)} intervals\n")
    
    viz = Visualizer(grid_size=(3, 4))
    
    output_dir = Path("../results/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    viz.create_annotated_video(
        video_path=video_file,
        point_detections=point_detections,
        intervals=intervals,
        output_path=str(output_dir / "annotated_video.mp4"),
        sample_rate=30
    )
    
    viz.create_timeline_visualization(
        intervals=intervals,
        output_path=str(output_dir / "timeline.png")
    )
    
    viz.create_grid_heatmap(
        intervals=intervals,
        output_path=str(output_dir / "grid_heatmap.png")
    )
    
    print(f"Output: {output_dir.absolute()}/")


if __name__ == "__main__":
    test_visualizer()