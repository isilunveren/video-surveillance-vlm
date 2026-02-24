The system processes videos in two stages. In Level 1, Gemini 2.0 Flash analyzes sampled frames on a 3×4 spatial grid, 
detecting objects, actions, and confidence levels. In Level 2, these detections are converted into temporal intervals, 
spatial relationships are computed using Manhattan distance, and a 3-stage error correction pipeline (noise filtering, 
confidence boosting, occlusion handling) improves output quality.
The system was tested on 10 videos across diverse scenarios — indoor/outdoor, human interactions, object manipulation,
and animal tracking — including 3 homemade recordings, achieving high confidence rates across all cases.
