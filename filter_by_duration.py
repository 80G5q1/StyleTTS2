#!/usr/bin/env python3
"""
Filter train_list.txt to keep only clips within a given duration range.
Writes matching lines to train_list_short.txt.

Usage:
    python filter_by_duration.py [--max 2.5] [--min 0.5] [--wavdir Data/wavs]
                                 [--input train_list.txt.full]
                                 [--output train_list_short.txt]
"""
import os
import wave
import argparse
import contextlib

def get_duration(path):
    """Get WAV duration in seconds."""
    with contextlib.closing(wave.open(path, 'r')) as w:
        return w.getnframes() / w.getframerate()

def main():
    parser = argparse.ArgumentParser(description="Filter training list by audio duration")
    parser.add_argument("--input",  default="train_list.txt.full", help="Input file")
    parser.add_argument("--output", default="train_list_short.txt", help="Output file")
    parser.add_argument("--wavdir", default="Data/wavs",           help="Directory containing WAV files")
    parser.add_argument("--max",    type=float, default=2.5,       help="Max duration in seconds (default: 2.5)")
    parser.add_argument("--min",    type=float, default=0.5,       help="Min duration in seconds (default: 0.5)")
    args = parser.parse_args()

    kept = 0
    skipped_long = 0
    skipped_short = 0
    skipped_missing = 0
    total = 0

    with open(args.input, 'r', encoding='utf-8') as fin, \
         open(args.output, 'w', encoding='utf-8') as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1

            # Format: filename.wav|phonemes|speaker_id
            filename = line.split('|')[0]
            wav_path = os.path.join(args.wavdir, filename)

            if not os.path.exists(wav_path):
                skipped_missing += 1
                continue

            dur = get_duration(wav_path)

            if dur > args.max:
                skipped_long += 1
            elif dur < args.min:
                skipped_short += 1
            else:
                fout.write(line + '\n')
                kept += 1

    print(f"Total:          {total}")
    print(f"Kept:           {kept}  ({args.min}s - {args.max}s)")
    print(f"Too long:       {skipped_long}  (> {args.max}s)")
    print(f"Too short:      {skipped_short}  (< {args.min}s)")
    print(f"Missing WAV:    {skipped_missing}")
    print(f"\nWritten to: {args.output}")

if __name__ == "__main__":
    main()
