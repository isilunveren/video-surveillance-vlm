from google import genai
from google.genai import types
from PIL import Image
from pathlib import Path
from typing import Dict, List, Any
import json
import time
import re
import os


class GeminiAnalyzer:
    
    def __init__(self, api_key: str = None, grid_size: tuple = (3, 3)):

        self.grid_size = grid_size
        self.grid_labels = self._generate_grid_labels()
        
        if api_key is None:
            api_key = os.environ.get('GOOGLE_API_KEY')
            if api_key is None:
                raise ValueError(
                    "API key required! Either pass api_key parameter or set GOOGLE_API_KEY environment variable"
                )
        
        self.client = genai.Client(api_key=api_key)
    
    def _generate_grid_labels(self) -> List[List[str]]:
        rows, cols = self.grid_size
        row_letters = [chr(65 + i) for i in range(rows)]
        
        labels = []
        for row_letter in row_letters:
            row_labels = [f"{row_letter}{col+1}" for col in range(cols)]
            labels.append(row_labels)
        
        return labels
    
    def _create_analysis_prompt(self) -> str:
        grid_layout = "\n".join([" | ".join(row) for row in self.grid_labels])
        
        prompt = f"""Analyze this surveillance video frame divided into a {self.grid_size[0]}x{self.grid_size[1]} grid.

Grid Layout:
{grid_layout}

For each grid cell that contains something relevant, identify:
1. Objects present (person, car, package, table, chair, bottle, laptop, phone, bag, book, etc.)
2. Simple actions (person sitting, person standing, person walking, person holding object, person using laptop, etc.)
3. Object relationships (person near table, object on table, etc.)

Important Instructions:
- Only report what you actually see in the image
- Specify the grid cell location for each detection (e.g., A1, B2, C3)
- Be specific about object types and actions
- If multiple objects in same cell, list all of them
- Use simple, clear descriptions
- Assign confidence level: high, medium, or low

Format your response ONLY as a JSON object (no markdown, no code blocks):
{{
  "detections": [
    {{
      "grid_cell": "B2",
      "object_type": "person",
      "action": "sitting",
      "confidence": "high"
    }},
    {{
      "grid_cell": "A1",
      "object_type": "table",
      "action": "none",
      "confidence": "high"
    }}
  ]
}}

Respond ONLY with the JSON object, nothing else. No markdown formatting, no code blocks, just pure JSON."""
        
        return prompt
    
    def analyze_frame(self, frame_path: str, frame_id: int, timestamp: float) -> Dict[str, Any]:

        print(f"Analyzing frame {frame_id} (t={timestamp:.2f}s)...", end=" ", flush=True)
        
        try:
            image = Image.open(frame_path)
            prompt = self._create_analysis_prompt()
            
            start_time = time.time()
            
            response = self.client.models.generate_content(
                model='gemini-2.0-flash-exp',
                contents=[prompt, image]
            )
            
            elapsed_time = time.time() - start_time
            gemini_output = response.text
            detections = self._parse_gemini_response(gemini_output)
            
            result = {
                'frame_id': frame_id,
                'timestamp': timestamp,
                'frame_path': frame_path,
                'detections': detections,
                'raw_gemini_output': gemini_output,
                'processing_time': elapsed_time
            }
            
            print(f"Found {len(detections)} detection(s) ({elapsed_time:.1f}s)")
            return result
            
        except Exception as e:
            print(f"Error: {e}")
            return {
                'frame_id': frame_id,
                'timestamp': timestamp,
                'frame_path': frame_path,
                'detections': [],
                'error': str(e)
            }
    
    def _parse_gemini_response(self, gemini_output: str) -> List[Dict]:

        try:
            cleaned = gemini_output.strip()
            if cleaned.startswith('```'):
                cleaned = re.sub(r'^```(?:json)?\s*\n', '', cleaned)
                cleaned = re.sub(r'\n```\s*$', '', cleaned)
            
            json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            
            if json_match:
                json_str = json_match.group(0)
                data = json.loads(json_str)
                
                if 'detections' in data:
                    return data['detections']
            
            print("Could not parse JSON from Gemini response")
            return []
            
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            return []
    
    def analyze_multiple_frames(self, frames_data: List[Dict], 
                                max_frames: int = None,
                                delay_between_frames: float = 0.5) -> List[Dict]:
        if max_frames:
            frames_to_analyze = frames_data[:max_frames]
        else:
            frames_to_analyze = frames_data
        
        print(f"\nAnalyzing {len(frames_to_analyze)} frames with Gemini...\n")
        
        results = []
        
        for i, frame_data in enumerate(frames_to_analyze):
            if 'saved_path' not in frame_data:
                print(f"Frame {i} has no saved_path, skipping")
                continue
            
            result = self.analyze_frame(
                frame_path=frame_data['saved_path'],
                frame_id=frame_data['frame_id'],
                timestamp=frame_data['timestamp']
            )
            
            results.append(result)
            
            if i < len(frames_to_analyze) - 1:
                time.sleep(delay_between_frames)
        
        total_detections = sum(len(r['detections']) for r in results)
        avg_time = sum(r.get('processing_time', 0) for r in results) / len(results) if results else 0
        
        print(f"\nAnalysis complete: {len(results)} frames, {total_detections} detections")
        print(f"Average time: {avg_time:.2f}s per frame")
        
        return results
    
    def save_analysis_results(self, results: List[Dict], output_file: str):
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved: {output_file}")
    
    def print_detection_summary(self, results: List[Dict]):

        print("\nDetection Summary:")
        
        for result in results:
            frame_id = result['frame_id']
            timestamp = result['timestamp']
            detections = result['detections']
            proc_time = result.get('processing_time', 0)
            
            if detections:
                print(f"Frame {frame_id} (t={timestamp:.2f}s, {proc_time:.1f}s):")
                for det in detections:
                    grid = det.get('grid_cell', 'unknown')
                    obj_type = det.get('object_type', 'unknown')
                    action = det.get('action', 'none')
                    confidence = det.get('confidence', 'unknown')
                    
                    if action and action != 'none':
                        print(f"  {grid}: {obj_type} ({action}) [{confidence}]")
                    else:
                        print(f"  {grid}: {obj_type} [{confidence}]")
                print()


def test_gemini_analyzer():
    """Test Gemini analyzer"""
    print("Gemini Analyzer Test\n")
    
    api_key = os.environ.get('GOOGLE_API_KEY')
    
    if not api_key:
        print("API Key not found!")
        return
    
    try:
        analyzer = GeminiAnalyzer(grid_size=(3, 3))
        
        print("Grid Layout:")
        for row in analyzer.grid_labels:
            print(f"  {' | '.join(row)}")
        
        print("\nGemini Analyzer initialized successfully!")
        print("To analyze frames:")
        print("  analyzer.analyze_frame('frame.jpg', frame_id=0, timestamp=0.0)")
        
    except Exception as e:
        print(f"Test failed: {e}")


if __name__ == "__main__":
    test_gemini_analyzer()