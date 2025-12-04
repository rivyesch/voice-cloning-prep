#!/usr/bin/env python3
"""
Audio Splitter for Voice Cloning Dataset Preparation
Automatically splits a long audio file into individual utterances based on silence detection.
"""

import os
import argparse
from pathlib import Path
from pydub import AudioSegment
from pydub.silence import detect_nonsilent
from pydub.utils import make_chunks
import json


def split_on_silence(audio_file, output_dir, 
                     min_silence_len=500, 
                     silence_thresh=-40,
                     keep_silence=100,
                     min_segment_len=1000,
                     max_segment_len=30000,
                     export_format="wav"):
    """
    Split audio file based on silence detection.
    
    Parameters:
    - audio_file: Path to input audio file
    - output_dir: Directory to save split files
    - min_silence_len: Minimum length of silence (in ms) to be used for splitting (default: 500ms)
    - silence_thresh: Silence threshold in dBFS (default: -40dBFS, lower = stricter)
    - keep_silence: Amount of silence to keep at edges (in ms, default: 100ms)
    - min_segment_len: Minimum length for a valid segment (in ms, default: 1000ms)
    - max_segment_len: Maximum length for a segment (in ms, default: 30000ms)
    - export_format: Output format (wav, mp3, etc.)
    """
    
    print(f"Loading audio file: {audio_file}")
    audio = AudioSegment.from_file(audio_file)
    
    print(f"Audio loaded: {len(audio)/1000:.2f} seconds, {audio.frame_rate}Hz, {audio.channels} channel(s)")
    
    # Detect non-silent chunks
    print(f"\nDetecting speech segments...")
    print(f"  - Min silence length: {min_silence_len}ms")
    print(f"  - Silence threshold: {silence_thresh}dBFS")
    print(f"  - Keep silence padding: {keep_silence}ms")
    
    nonsilent_ranges = detect_nonsilent(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh,
        seek_step=1
    )
    
    print(f"Found {len(nonsilent_ranges)} potential segments")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Process and export segments
    segments_info = []
    valid_segments = 0
    
    for i, (start_ms, end_ms) in enumerate(nonsilent_ranges):
        # Add silence padding
        start_with_padding = max(0, start_ms - keep_silence)
        end_with_padding = min(len(audio), end_ms + keep_silence)
        
        segment_length = end_with_padding - start_with_padding
        
        # Filter by length
        if segment_length < min_segment_len:
            print(f"  Skipping segment {i+1}: too short ({segment_length}ms)")
            continue
            
        if segment_length > max_segment_len:
            print(f"  Warning: Segment {i+1} is long ({segment_length/1000:.2f}s)")
        
        # Extract segment
        segment = audio[start_with_padding:end_with_padding]
        
        # Generate filename
        output_filename = f"segment_{valid_segments+1:04d}.{export_format}"
        output_path = os.path.join(output_dir, output_filename)
        
        # Export
        segment.export(output_path, format=export_format)
        
        # Store metadata
        segments_info.append({
            "filename": output_filename,
            "index": valid_segments + 1,
            "start_ms": start_with_padding,
            "end_ms": end_with_padding,
            "duration_ms": segment_length,
            "duration_sec": segment_length / 1000
        })
        
        valid_segments += 1
        
        if valid_segments % 10 == 0:
            print(f"  Processed {valid_segments} segments...")
    
    print(f"\n✓ Successfully split into {valid_segments} segments")
    print(f"  Output directory: {output_dir}")
    
    # Save metadata
    metadata_file = os.path.join(output_dir, "segments_metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump({
            "total_segments": valid_segments,
            "source_file": os.path.basename(audio_file),
            "parameters": {
                "min_silence_len": min_silence_len,
                "silence_thresh": silence_thresh,
                "keep_silence": keep_silence,
                "min_segment_len": min_segment_len,
                "max_segment_len": max_segment_len
            },
            "segments": segments_info
        }, f, indent=2)
    
    print(f"  Metadata saved: {metadata_file}")
    
    # Print statistics
    durations = [s["duration_sec"] for s in segments_info]
    print(f"\nStatistics:")
    print(f"  Average duration: {sum(durations)/len(durations):.2f}s")
    print(f"  Shortest: {min(durations):.2f}s")
    print(f"  Longest: {max(durations):.2f}s")
    
    return segments_info


def analyze_audio(audio_file, sample_duration=60):
    """
    Analyze audio to help determine optimal splitting parameters.
    """
    print(f"Analyzing audio file: {audio_file}")
    audio = AudioSegment.from_file(audio_file)
    
    # Take a sample (first N seconds)
    sample = audio[:sample_duration * 1000]
    
    print(f"\nAudio Properties:")
    print(f"  Total duration: {len(audio)/1000:.2f} seconds ({len(audio)/60000:.2f} minutes)")
    print(f"  Sample rate: {audio.frame_rate}Hz")
    print(f"  Channels: {audio.channels}")
    print(f"  Sample width: {audio.sample_width} bytes")
    print(f"  Average dBFS: {audio.dBFS:.2f}")
    print(f"  Max dBFS: {audio.max_dBFS:.2f}")
    
    # Test different silence thresholds on sample
    print(f"\nTesting silence detection on first {sample_duration}s:")
    thresholds = [-50, -45, -40, -35, -30]
    
    for thresh in thresholds:
        ranges = detect_nonsilent(sample, min_silence_len=300, silence_thresh=thresh)
        print(f"  Threshold {thresh}dBFS: {len(ranges)} segments detected")
    
    print(f"\nRecommended starting parameters:")
    print(f"  --silence-thresh: {audio.dBFS - 5:.0f} (slightly below average)")
    print(f"  --min-silence-len: 500 (good for natural pauses)")


def main():
    parser = argparse.ArgumentParser(
        description="Split audio file for voice cloning dataset preparation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze audio first to determine parameters
  python audio_splitter.py input.mp3 --analyze
  
  # Basic split with defaults
  python audio_splitter.py input.mp3 output_segments/
  
  # Custom parameters for shorter pauses
  python audio_splitter.py input.mp3 output/ --min-silence-len 300 --silence-thresh -35
  
  # For very quiet recordings
  python audio_splitter.py input.mp3 output/ --silence-thresh -50
        """
    )
    
    parser.add_argument("input_file", help="Input audio file path")
    parser.add_argument("output_dir", nargs="?", default="split_audio", 
                       help="Output directory (default: split_audio)")
    parser.add_argument("--analyze", action="store_true", 
                       help="Analyze audio and suggest parameters (no splitting)")
    parser.add_argument("--min-silence-len", type=int, default=500,
                       help="Minimum silence length in ms (default: 500)")
    parser.add_argument("--silence-thresh", type=int, default=-40,
                       help="Silence threshold in dBFS (default: -40)")
    parser.add_argument("--keep-silence", type=int, default=100,
                       help="Silence padding in ms (default: 100)")
    parser.add_argument("--min-segment-len", type=int, default=1000,
                       help="Minimum segment length in ms (default: 1000)")
    parser.add_argument("--max-segment-len", type=int, default=30000,
                       help="Maximum segment length in ms (default: 30000)")
    parser.add_argument("--format", default="wav",
                       help="Output format (default: wav)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_file):
        print(f"Error: Input file '{args.input_file}' not found")
        return 1
    
    if args.analyze:
        analyze_audio(args.input_file)
    else:
        split_on_silence(
            args.input_file,
            args.output_dir,
            min_silence_len=args.min_silence_len,
            silence_thresh=args.silence_thresh,
            keep_silence=args.keep_silence,
            min_segment_len=args.min_segment_len,
            max_segment_len=args.max_segment_len,
            export_format=args.format
        )
    
    return 0


if __name__ == "__main__":
    exit(main())
