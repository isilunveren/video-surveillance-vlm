import sys
import json
from pathlib import Path
import time
from datetime import datetime
from video_processor import VideoProcessor
from gemini_analyzer import GeminiAnalyzer
from interval_detector import IntervalDetector
from spatial_reasoner import ISEQLSpatialReasoner
from error_corrector import ErrorCorrector
from visualizer import Visualizer
import cv2


class MultiVideoTester:
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.results = []
    
    def test_video(self, 
                   video_path: str,
                   video_name: str,
                   grid_size: tuple = (3, 4)) -> dict:
        print(f"\n{'='*70}")
        print(f"Testing: {video_name}")
        print(f"{'='*70}\n")
        
        video_path = Path(video_path)
        if not video_path.exists():
            print(f"Video not found: {video_path}")
            return None
        
        output_dir = Path(f"../results/multi_video_test/{video_name.replace(' ', '_')}")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        start_time = time.time()
        
        try:
            # Video processing
            print("Step 1: Processing video...")
            
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps
            cap.release()
            
            sample_rate = max(1, int(fps / 1))
            
            processor = VideoProcessor(grid_size=grid_size, sample_rate=sample_rate)
            frames_dir = output_dir / "frames"
            frames_data = processor.extract_frames(str(video_path), output_dir=str(frames_dir))
            
            print(f"Extracted {len(frames_data)} frames\n")
            
            # VLM analysis
            print("Step 2: Analyzing with VLM...")
            
            analyzer = GeminiAnalyzer(api_key=self.api_key, grid_size=grid_size)
            
            analysis_results = analyzer.analyze_multiple_frames(
                frames_data=frames_data,
                max_frames=None
            )
            
            total_detections = sum(len(r['detections']) for r in analysis_results)
            avg_time = sum(r.get('processing_time', 0) for r in analysis_results) / len(analysis_results) if analysis_results else 0
            
            print(f"{total_detections} detections, {avg_time:.2f}s avg\n")
            
            with open(output_dir / "vlm_analysis.json", 'w') as f:
                json.dump(analysis_results, f, indent=2)
            
            # Interval detection
            print("Step 3: Detecting intervals...")
            
            detector = IntervalDetector(
                min_interval_duration=0.0,
                max_gap_duration=2.0,
                confidence_threshold="low"
            )
            
            intervals = detector.aggregate_to_intervals(analysis_results)
            
            print(f"Created {len(intervals)} intervals\n")
            
            # Spatial reasoning
            print("Step 4: Spatial reasoning...")
            
            reasoner = ISEQLSpatialReasoner(grid_size=grid_size)
            intervals_with_spatial = reasoner.detect_spatial_relationships(intervals)
            
            relationships_count = sum(len(i.get('spatial_relationships', [])) for i in intervals_with_spatial)
            
            print(f"Found {relationships_count} spatial relationships\n")
            
            # Error correction
            print("Step 5: Correcting errors...")
            
            corrector = ErrorCorrector(
                min_frame_threshold=1,
                confidence_boost_threshold=3,
                max_occlusion_gap=2
            )
            
            corrected_intervals = corrector.apply_all_corrections(
                intervals=intervals_with_spatial,
                point_detections=analysis_results
            )
            
            print(f"Final {len(corrected_intervals)} intervals\n")
            
            with open(output_dir / "final_intervals.json", 'w') as f:
                json.dump(corrected_intervals, f, indent=2)
            
            # Visualization
            print("Step 6: Creating visualizations...")
            
            viz = Visualizer(grid_size=grid_size)
            
            viz.create_timeline_visualization(
                corrected_intervals,
                str(output_dir / "timeline.png")
            )
            
            viz.create_grid_heatmap(
                corrected_intervals,
                str(output_dir / "heatmap.png")
            )
            
            print("Visualizations created\n")
            
            elapsed_time = time.time() - start_time
            
            result = {
                'video_name': video_name,
                'video_path': str(video_path),
                'video_info': {
                    'fps': fps,
                    'resolution': f"{width}x{height}",
                    'total_frames': total_frames,
                    'duration_seconds': duration
                },
                'processing': {
                    'frames_extracted': len(frames_data),
                    'frames_analyzed': len(analysis_results),
                    'sample_rate': sample_rate,
                    'total_time_seconds': elapsed_time
                },
                'results': {
                    'total_detections': total_detections,
                    'intervals_created': len(intervals),
                    'intervals_after_correction': len(corrected_intervals),
                    'spatial_relationships': relationships_count,
                    'avg_vlm_time_per_frame': avg_time
                },
                'output_directory': str(output_dir)
            }
            
            print(f"{'='*70}")
            print(f"{video_name} - Complete")
            print(f"{'='*70}")
            print(f"Time: {elapsed_time:.1f}s | {total_detections} detections -> {len(corrected_intervals)} intervals")
            print(f"Output: {output_dir}\n")
            
            return result
            
        except Exception as e:
            print(f"\nError processing {video_name}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def test_multiple_videos(self, video_configs: list) -> list:
        print(f"\n{'='*70}")
        print(f"Multi-Video Test: {len(video_configs)} videos")
        print(f"{'='*70}\n")
        
        results = []
        
        for i, config in enumerate(video_configs, 1):
            print(f"\n{'='*70}")
            print(f"Video {i}/{len(video_configs)}")
            print(f"{'='*70}")
            
            result = self.test_video(
                video_path=config['path'],
                video_name=config['name'],
                grid_size=config.get('grid_size', (3, 4))
            )
            
            if result:
                results.append(result)
            
            if i < len(video_configs):
                wait_time = 60
                print(f"\nWaiting {wait_time}s for API quota reset...")
                print(f"Progress: {i}/{len(video_configs)} complete, {len(video_configs) - i} remaining")
                
                for remaining in range(wait_time, 0, -10):
                    print(f"  {remaining}s remaining...", end='\r')
                    time.sleep(10)
                
                print("  Ready for next video!\n")
        
        self._create_summary_report(results)
        
        return results
    
    def _create_summary_report(self, results: list):
        
        if not results:
            return
        
        print(f"\n{'='*70}")
        print("Summary Report")
        print(f"{'='*70}\n")
        
        print(f"{'Video':<35} {'Detections':<12} {'Intervals':<10} {'Relations':<10} {'Time (s)':<10}")
        print("-" * 77)
        
        for r in results:
            name = r['video_name'][:34]
            detections = r['results']['total_detections']
            intervals = r['results']['intervals_after_correction']
            relationships = r['results']['spatial_relationships']
            time_taken = r['processing']['total_time_seconds']
            
            print(f"{name:<35} {detections:<12} {intervals:<10} {relationships:<10} {time_taken:<10.1f}")
        
        print(f"\n{'='*70}")
        
        total_detections = sum(r['results']['total_detections'] for r in results)
        total_intervals = sum(r['results']['intervals_after_correction'] for r in results)
        total_relationships = sum(r['results']['spatial_relationships'] for r in results)
        total_time = sum(r['processing']['total_time_seconds'] for r in results)
        total_frames = sum(r['processing']['frames_analyzed'] for r in results)
        
        print("\nOverall Statistics:")
        print(f"  Videos tested: {len(results)}")
        print(f"  Total frames: {total_frames}")
        print(f"  Total detections: {total_detections}")
        print(f"  Total intervals: {total_intervals}")
        print(f"  Total relationships: {total_relationships}")
        print(f"  Total time: {total_time:.1f}s")
        print(f"  Avg time per video: {total_time/len(results):.1f}s")
        print(f"  Avg detections per video: {total_detections/len(results):.1f}")
        
        summary_file = Path("../results/multi_video_test/summary.json")
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(summary_file, 'w') as f:
            json.dump({
                'test_date': datetime.now().isoformat(),
                'videos_tested': len(results),
                'total_frames': total_frames,
                'total_detections': total_detections,
                'total_intervals': total_intervals,
                'total_relationships': total_relationships,
                'results': results
            }, f, indent=2)
        
        print(f"\nSummary saved: {summary_file}")
        print("Multi-video test complete!\n")


def main():
    
    import os
    api_key = os.environ.get('GOOGLE_API_KEY')
    
    if not api_key:
        print("\nGOOGLE_API_KEY not found")
        return
    
    video_configs = [
        {
            'path': '../data/videos/baby_and_mom.mp4',
            'name': 'Video 01 - Baby and Mom',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/cooking_cookie.mp4',
            'name': 'Video 02 - Cooking Cookie',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/kids_turning.mp4',
            'name': 'Video 03 - Kids Turning',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/man_and_dog_walking.mp4',
            'name': 'Video 04 - Man and Dog Walking',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/object_removed.mp4',
            'name': 'Video 05 - Object Removed (Sunglasses)',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/object_replaced_with_other.mp4',
            'name': 'Video 06 - Object Replaced',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/park_walk.mp4',
            'name': 'Video 07 - Park Walk',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/pouring_water.mp4',
            'name': 'Video 08 - Pouring Water',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/turning_pages.mp4',
            'name': 'Video 09 - Turning Pages',
            'grid_size': (3, 4)
        },
        {
            'path': '../data/videos/veg_chop.mp4',
            'name': 'Video 10 - Chopping Vegetables',
            'grid_size': (3, 4)
        },
    ]
    
    print(f"\n{'='*70}")
    print(f"Total videos: {len(video_configs)}")
    
    tester = MultiVideoTester(api_key=api_key)
    results = tester.test_multiple_videos(video_configs)
    
    print(f"\n{'='*70}")
    print("All tests completed successfully!")

if __name__ == "__main__":
    main()