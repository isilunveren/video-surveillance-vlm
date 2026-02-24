import sys
from pathlib import Path
import json
import os

from video_processor import VideoProcessor
from gemini_analyzer import GeminiAnalyzer


def analyze_video_with_gemini(video_path: str, 
                               api_key: str = None,
                               grid_size: tuple = (3, 4),
                               sample_rate: int = 30,
                               max_frames: int = 10,
                               output_dir: str = "../results/gemini_analysis"):

    print(f"\nStarting analysis: {video_path}")
    print(f"Grid: {grid_size} | Sample rate: {sample_rate} | Max frames: {max_frames}\n")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Extract frames
    print("Extracting frames...")
    processor = VideoProcessor(grid_size=grid_size, sample_rate=sample_rate)
    frames_dir = output_path / "frames"
    frames_data = processor.extract_frames(video_path, output_dir=str(frames_dir))
    
    # Create grid overlays
    print("Creating grid overlays...")
    import cv2
    frames_with_grid_dir = output_path / "frames_with_grid"
    frames_with_grid_dir.mkdir(exist_ok=True)
    
    for frame_data in frames_data[:max_frames]:
        frame_path = frame_data['saved_path']
        frame = cv2.imread(frame_path)
        frame_with_grid = processor.draw_grid(frame, with_labels=True)
        grid_filename = f"grid_{Path(frame_path).name}"
        grid_path = frames_with_grid_dir / grid_filename
        cv2.imwrite(str(grid_path), frame_with_grid)

    # Analyze with Gemini
    print("Analyzing frames with Gemini...")
    analyzer = GeminiAnalyzer(api_key=api_key, grid_size=grid_size)
    analysis_results = analyzer.analyze_multiple_frames(
        frames_data=frames_data,
        max_frames=max_frames,
        delay_between_frames=0.5
    )
    
    # Save results
    print("Saving results...")
    analysis_json = output_path / "gemini_analysis_results.json"
    analyzer.save_analysis_results(analysis_results, str(analysis_json))
    
    frames_json = output_path / "frames_metadata.json"
    processor.save_frames_info(frames_data, str(frames_json))
    
    total_proc_time = sum(r.get('processing_time', 0) for r in analysis_results)
    avg_proc_time = total_proc_time / len(analysis_results) if analysis_results else 0
    
    summary = {
        'video_path': video_path,
        'grid_size': grid_size,
        'sample_rate': sample_rate,
        'total_frames_in_video': len(frames_data),
        'frames_analyzed': len(analysis_results),
        'total_detections': sum(len(r['detections']) for r in analysis_results),
        'total_processing_time_seconds': total_proc_time,
        'average_processing_time_per_frame_seconds': avg_proc_time,
        'output_directory': str(output_path)
    }
    
    summary_json = output_path / "analysis_summary.json"
    with open(summary_json, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    analyzer.print_detection_summary(analysis_results)
    print(f"\nResults saved to: {output_path.absolute()}")
    print(f"Processing time: {total_proc_time:.1f}s ({avg_proc_time:.1f}s per frame)\n")
    
    return {
        'frames_data': frames_data,
        'analysis_results': analysis_results,
        'summary': summary
    }


def main():    
    api_key = os.environ.get('GOOGLE_API_KEY')
    
    if not api_key:
        print("\nGOOGLE_API_KEY not found")
        return
    
    video_path = "../data/videos/test_video.mp4"
    grid_size = (3, 4)
    sample_rate = 30 
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    
    if not Path(video_path).exists():
        print(f"\nError: Video not found: {video_path}")
        return
    
    try:
        results = analyze_video_with_gemini(
            video_path=video_path,
            api_key=api_key,
            grid_size=grid_size,
            sample_rate=sample_rate,
            max_frames=max_frames
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()