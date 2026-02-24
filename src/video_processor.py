import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict
import json


class VideoProcessor:    
    def __init__(self, grid_size: Tuple[int, int] = (3, 3), sample_rate: int = 1):

        self.grid_size = grid_size
        self.sample_rate = sample_rate
        self.grid_labels = self._generate_grid_labels()
        
    def _generate_grid_labels(self) -> List[List[str]]:

        rows, cols = self.grid_size
        row_letters = [chr(65 + i) for i in range(rows)]
        
        labels = []
        for row_letter in row_letters:
            row_labels = [f"{row_letter}{col+1}" for col in range(cols)]
            labels.append(row_labels)
        
        return labels
    
    def extract_frames(self, video_path: str, output_dir: str = None) -> List[Dict]:

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video: {fps} fps, {total_frames} frames, {width}x{height}")
        print(f"Sample rate: every {self.sample_rate} frame(s)")
        
        frames_data = []
        frame_count = 0
        extracted_count = 0
        
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if frame_count % self.sample_rate == 0:
                timestamp = frame_count / fps
                
                frame_info = {
                    'frame_id': extracted_count,
                    'original_frame_number': frame_count,
                    'timestamp': round(timestamp, 3),
                    'width': width,
                    'height': height,
                    'frame': frame
                }
                
                if output_dir:
                    frame_filename = f"frame_{extracted_count:05d}.jpg"
                    frame_path = output_path / frame_filename
                    cv2.imwrite(str(frame_path), frame)
                    frame_info['saved_path'] = str(frame_path)
                
                frames_data.append(frame_info)
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        
        print(f"Extracted {extracted_count} frames (out of {total_frames})")
        
        return frames_data
    
    def draw_grid(self, frame: np.ndarray, with_labels: bool = True) -> np.ndarray:
        frame_with_grid = frame.copy()
        height, width = frame.shape[:2]
        
        rows, cols = self.grid_size
        cell_height = height // rows
        cell_width = width // cols
        
        for i in range(1, cols):
            x = i * cell_width
            cv2.line(frame_with_grid, (x, 0), (x, height), (0, 255, 0), 2)
        
        for i in range(1, rows):
            y = i * cell_height
            cv2.line(frame_with_grid, (0, y), (width, y), (0, 255, 0), 2)
        
        if with_labels:
            for i, row_labels in enumerate(self.grid_labels):
                for j, label in enumerate(row_labels):
                    x = j * cell_width + 10
                    y = i * cell_height + 30
                    
                    cv2.rectangle(
                        frame_with_grid,
                        (x - 5, y - 25),
                        (x + 50, y + 5),
                        (0, 0, 0),
                        -1
                    )
                    
                    cv2.putText(
                        frame_with_grid,
                        label,
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )
        
        return frame_with_grid
    
    def get_grid_cell_coordinates(self, grid_label: str) -> Dict:
        row_letter = grid_label[0]
        col_number = int(grid_label[1:])
        
        row_idx = ord(row_letter) - 65
        col_idx = col_number - 1
        
        return {
            'grid_label': grid_label,
            'row_index': row_idx,
            'col_index': col_idx,
            'row_letter': row_letter,
            'col_number': col_number
        }
    
    def get_adjacent_cells(self, grid_label: str) -> List[str]:

        coords = self.get_grid_cell_coordinates(grid_label)
        row_idx = coords['row_index']
        col_idx = coords['col_index']
        
        rows, cols = self.grid_size
        
        directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]
        
        adjacent = []
        for d_row, d_col in directions:
            new_row = row_idx + d_row
            new_col = col_idx + d_col
            
            if 0 <= new_row < rows and 0 <= new_col < cols:
                new_label = self.grid_labels[new_row][new_col]
                adjacent.append(new_label)
        
        return adjacent
    
    def calculate_grid_distance(self, label1: str, label2: str) -> int:

        coords1 = self.get_grid_cell_coordinates(label1)
        coords2 = self.get_grid_cell_coordinates(label2)
        
        distance = abs(coords1['row_index'] - coords2['row_index']) + \
                   abs(coords1['col_index'] - coords2['col_index'])
        
        return distance
    
    def save_frames_info(self, frames_data: List[Dict], output_file: str):

        frames_info = []
        for frame_data in frames_data:
            info = {k: v for k, v in frame_data.items() if k != 'frame'}
            frames_info.append(info)
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(frames_info, f, indent=2)
        
        print(f"Frame information saved: {output_file}")


def test_video_processor():
    processor = VideoProcessor(grid_size=(3, 3), sample_rate=1)
    
    print("Grid Labels:")
    for row in processor.grid_labels:
        print(f"  {row}")
    
    print("\nGrid Tests:")
    
    test_cell = "B2"
    adjacent = processor.get_adjacent_cells(test_cell)
    print(f"  {test_cell}'s neighbors: {adjacent}")
    
    distance = processor.calculate_grid_distance("A1", "C3")
    print(f"  Distance between A1 and C3: {distance}")

if __name__ == "__main__":
    test_video_processor()