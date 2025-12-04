#!/usr/bin/env python3
"""
Intelligent Audio Selector for Voice Cloning
Analyzes audio segments and recommends the best ones for training based on:
- Audio quality metrics
- Diversity (pitch range, energy variation)
- Duration distribution
- Spectral characteristics
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
from pydub import AudioSegment
from pydub.utils import mediainfo
import librosa
import soundfile as sf


def analyze_audio_features(audio_path):
    """
    Extract comprehensive audio features for quality assessment.
    """
    # Load audio with librosa for feature extraction
    y, sr = librosa.load(audio_path, sr=None)
    
    features = {}
    
    # 1. Duration
    features['duration'] = len(y) / sr
    
    # 2. Energy/Volume metrics
    rms = librosa.feature.rms(y=y)[0]
    features['mean_energy'] = float(np.mean(rms))
    features['energy_std'] = float(np.std(rms))
    features['energy_range'] = float(np.max(rms) - np.min(rms))
    
    # 3. Pitch/Fundamental frequency
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_values = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        if pitch > 0:  # Filter out zeros
            pitch_values.append(pitch)
    
    if pitch_values:
        features['mean_pitch'] = float(np.mean(pitch_values))
        features['pitch_std'] = float(np.std(pitch_values))
        features['pitch_range'] = float(np.max(pitch_values) - np.min(pitch_values))
    else:
        features['mean_pitch'] = 0
        features['pitch_std'] = 0
        features['pitch_range'] = 0
    
    # 4. Spectral features (timbre/quality)
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features['spectral_centroid'] = float(np.mean(spectral_centroids))
    features['spectral_centroid_std'] = float(np.std(spectral_centroids))
    
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features['spectral_rolloff'] = float(np.mean(spectral_rolloff))
    
    # 5. Zero crossing rate (correlates with noisiness)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features['zero_crossing_rate'] = float(np.mean(zcr))
    
    # 6. Tempo/rhythm (for expressiveness)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features['tempo'] = float(tempo)
    
    # 7. MFCCs (overall timbre/quality)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    features['mfcc_mean'] = float(np.mean(mfccs))
    features['mfcc_std'] = float(np.std(mfccs))
    
    # 8. Signal-to-noise ratio estimation
    # Split into voiced and unvoiced parts
    frame_length = 2048
    hop_length = 512
    energy_frames = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    
    # Assume bottom 20% energy is noise floor
    noise_floor = np.percentile(energy_frames, 20)
    signal_energy = np.mean(energy_frames)
    features['snr_estimate'] = float(20 * np.log10(signal_energy / (noise_floor + 1e-10)))
    
    return features


def score_segment(features, weights=None):
    """
    Score a segment based on features for voice cloning suitability.
    Higher score = better for training.
    """
    if weights is None:
        weights = {
            'duration': 1.0,      # Prefer medium-length segments
            'energy': 1.5,        # Good energy variation = expressiveness
            'pitch': 1.5,         # Pitch variation = expressiveness
            'quality': 2.0,       # Audio quality most important
            'snr': 2.0,          # Low noise critical
        }
    
    score = 0
    max_score = 0
    
    # Duration score (prefer 10-30 seconds)
    ideal_duration = 20
    duration_score = 1.0 - min(abs(features['duration'] - ideal_duration) / 30, 1.0)
    score += duration_score * weights['duration']
    max_score += weights['duration']
    
    # Energy variation (expressiveness)
    # Normalize by mean to get relative variation
    energy_variation = features['energy_std'] / (features['mean_energy'] + 1e-10)
    energy_score = min(energy_variation * 5, 1.0)  # Scale to 0-1
    score += energy_score * weights['energy']
    max_score += weights['energy']
    
    # Pitch variation (expressiveness)
    if features['mean_pitch'] > 0:
        pitch_variation = features['pitch_std'] / (features['mean_pitch'] + 1e-10)
        pitch_score = min(pitch_variation * 10, 1.0)
    else:
        pitch_score = 0
    score += pitch_score * weights['pitch']
    max_score += weights['pitch']
    
    # Audio quality (spectral characteristics)
    # Higher spectral centroid generally = clearer speech
    quality_score = min(features['spectral_centroid'] / 3000, 1.0)
    score += quality_score * weights['quality']
    max_score += weights['quality']
    
    # SNR score
    snr_score = min(max(features['snr_estimate'] / 30, 0), 1.0)  # Normalize to 0-1
    score += snr_score * weights['snr']
    max_score += weights['snr']
    
    # Normalize to 0-100 scale
    normalized_score = (score / max_score) * 100
    
    return normalized_score


def calculate_diversity_bonus(selected_features):
    """
    Calculate bonus for diverse set (different pitch ranges, energy levels, etc.)
    """
    if not selected_features:
        return 0
    
    pitch_ranges = [f['pitch_range'] for f in selected_features if f['pitch_range'] > 0]
    energy_ranges = [f['energy_range'] for f in selected_features]
    
    diversity_score = 0
    
    # Pitch diversity
    if pitch_ranges:
        pitch_diversity = np.std(pitch_ranges) / (np.mean(pitch_ranges) + 1e-10)
        diversity_score += min(pitch_diversity * 10, 20)
    
    # Energy diversity
    if energy_ranges:
        energy_diversity = np.std(energy_ranges) / (np.mean(energy_ranges) + 1e-10)
        diversity_score += min(energy_diversity * 10, 20)
    
    return diversity_score


def select_best_segments(segments_dir, metadata_path, num_to_select=10, output_json='recommendations.json'):
    """
    Analyze all segments and recommend the best ones for voice cloning.
    """
    print(f"🔍 Analyzing audio segments from: {segments_dir}\n")
    
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    all_analyses = []
    
    print("Extracting audio features...")
    for i, segment_info in enumerate(metadata['segments'], 1):
        filename = segment_info['filename']
        filepath = os.path.join(segments_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"  ⚠️  Skipping {filename}: file not found")
            continue
        
        print(f"  Analyzing {i}/{len(metadata['segments'])}: {filename}")
        
        try:
            features = analyze_audio_features(filepath)
            quality_score = score_segment(features)
            
            all_analyses.append({
                'filename': filename,
                'index': segment_info['index'],
                'duration': segment_info['duration_sec'],
                'features': features,
                'quality_score': quality_score
            })
        except Exception as e:
            print(f"    ❌ Error analyzing {filename}: {e}")
            continue
    
    print(f"\n✓ Analyzed {len(all_analyses)} segments")
    
    # Sort by quality score
    all_analyses.sort(key=lambda x: x['quality_score'], reverse=True)
    
    # Select top segments with diversity consideration
    selected = []
    remaining = all_analyses.copy()
    
    # Always take the top scorer
    if remaining:
        selected.append(remaining.pop(0))
    
    # For remaining slots, balance quality with diversity
    while len(selected) < num_to_select and remaining:
        best_score = -1
        best_idx = 0
        
        for idx, candidate in enumerate(remaining):
            # Base score is quality
            score = candidate['quality_score']
            
            # Add diversity bonus
            test_selected = selected + [candidate]
            diversity_bonus = calculate_diversity_bonus([s['features'] for s in test_selected])
            score += diversity_bonus
            
            if score > best_score:
                best_score = score
                best_idx = idx
        
        selected.append(remaining.pop(best_idx))
    
    # Generate recommendations
    recommendations = {
        'total_segments_analyzed': len(all_analyses),
        'recommended_count': len(selected),
        'selection_criteria': {
            'quality_metrics': ['SNR', 'spectral_quality', 'energy_variation', 'pitch_variation'],
            'diversity_metrics': ['pitch_range_diversity', 'energy_level_diversity'],
            'duration_preference': '10-30 seconds'
        },
        'recommended_segments': []
    }
    
    for rank, seg in enumerate(selected, 1):
        recommendations['recommended_segments'].append({
            'rank': rank,
            'filename': seg['filename'],
            'segment_index': seg['index'],
            'duration_sec': seg['duration'],
            'quality_score': round(seg['quality_score'], 2),
            'key_features': {
                'mean_pitch_hz': round(seg['features']['mean_pitch'], 2),
                'pitch_variation': round(seg['features']['pitch_std'], 2),
                'energy_level': round(seg['features']['mean_energy'], 4),
                'energy_variation': round(seg['features']['energy_std'], 4),
                'snr_db': round(seg['features']['snr_estimate'], 2)
            }
        })
    
    # Also include all analyzed segments for reference
    recommendations['all_segments_ranked'] = [
        {
            'rank': i + 1,
            'filename': seg['filename'],
            'quality_score': round(seg['quality_score'], 2),
            'duration': round(seg['duration'], 2)
        }
        for i, seg in enumerate(all_analyses)
    ]
    
    # Save recommendations
    with open(output_json, 'w') as f:
        json.dump(recommendations, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"📊 RECOMMENDATIONS FOR VOICE CLONING")
    print(f"{'='*60}\n")
    
    print(f"✨ Top {len(selected)} segments recommended:\n")
    for rec in recommendations['recommended_segments']:
        print(f"  #{rec['rank']} - {rec['filename']}")
        print(f"      Quality Score: {rec['quality_score']}/100")
        print(f"      Duration: {rec['duration_sec']:.1f}s")
        print(f"      Pitch variation: {rec['key_features']['pitch_variation']:.1f}Hz")
        print(f"      SNR: {rec['key_features']['snr_db']:.1f}dB")
        print()
    
    print(f"💾 Full analysis saved to: {output_json}")
    print(f"\n📁 Copy recommended files to a new folder:")
    print(f"   mkdir best_segments")
    for rec in recommendations['recommended_segments']:
        print(f"   copy {segments_dir}\\{rec['filename']} best_segments\\")
    
    return recommendations


def main():
    parser = argparse.ArgumentParser(
        description="Analyze audio segments and recommend best ones for voice cloning",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("segments_dir", help="Directory containing split audio segments")
    parser.add_argument("--metadata", default=None,
                       help="Path to segments_metadata.json (default: segments_dir/segments_metadata.json)")
    parser.add_argument("--count", type=int, default=10,
                       help="Number of segments to recommend (default: 10)")
    parser.add_argument("--output", default="recommendations.json",
                       help="Output JSON file (default: recommendations.json)")
    
    args = parser.parse_args()
    
    if args.metadata is None:
        args.metadata = os.path.join(args.segments_dir, "segments_metadata.json")
    
    if not os.path.exists(args.segments_dir):
        print(f"Error: Directory '{args.segments_dir}' not found")
        return 1
    
    if not os.path.exists(args.metadata):
        print(f"Error: Metadata file '{args.metadata}' not found")
        return 1
    
    select_best_segments(args.segments_dir, args.metadata, args.count, args.output)
    
    return 0


if __name__ == "__main__":
    exit(main())
