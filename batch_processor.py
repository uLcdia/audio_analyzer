import json
import os
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
from datetime import datetime

from audio_analyzer.compressed.comprehensive_extractor import ComprehensiveCompressedExtractor

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle numpy arrays and other numpy types."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, np.complexfloating):
            return {"real": float(obj.real), "imag": float(obj.imag)}
        return super().default(obj)


def serialize_features(features: Dict[str, Any]) -> Dict[str, Any]:
    """
    Serialize audio features to a JSON-compatible format.

    Args:
        features: Dictionary containing audio features with potential numpy arrays

    Returns:
        Dictionary with all numpy arrays converted to lists and other types serialized
    """
    serialized = {}

    for key, value in features.items():
        if isinstance(value, np.ndarray):
            serialized[key] = value.tolist()
        elif isinstance(value, (np.integer, np.floating)):
            serialized[key] = float(value) if isinstance(value, np.floating) else int(value)
        elif isinstance(value, np.bool_):
            serialized[key] = bool(value)
        elif isinstance(value, dict):
            # Recursively serialize nested dictionaries
            serialized[key] = serialize_features(value)
        elif value is None:
            serialized[key] = None
        else:
            serialized[key] = value

    return serialized


def write_features_to_json(features: Dict[str, Any], output_path: str,
                          audio_path: Optional[str] = None,
                          include_metadata: bool = True) -> None:
    """
    Write audio features to a JSON file.

    Args:
        features: Dictionary containing extracted audio features
        output_path: Path where the JSON file should be saved
        audio_path: Original audio file path (for metadata)
        include_metadata: Whether to include metadata in the JSON file
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Prepare the data structure
        json_data = {}

        if include_metadata:
            json_data["metadata"] = {
                "extraction_timestamp": datetime.now().isoformat(),
                "original_audio_path": audio_path,
                "feature_count": len(features)
            }

        # Serialize features
        json_data["features"] = serialize_features(features)

        # Write to JSON file
        with open(output_path, 'w') as f:
            json.dump(json_data, f, cls=NumpyEncoder, indent=2)

        logger.info(f"Features written to: {output_path}")

    except Exception as e:
        logger.error(f"Error writing features to JSON: {e}")
        raise


def get_supported_audio_extensions() -> List[str]:
    """Return list of supported audio file extensions."""
    return ['.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aac', '.wma']


def find_audio_files(directory: str, recursive: bool = True) -> List[str]:
    """
    Find all audio files in a directory.

    Args:
        directory: Path to the directory to search
        recursive: Whether to search subdirectories recursively

    Returns:
        List of audio file paths
    """
    audio_extensions = get_supported_audio_extensions()
    audio_files = []

    if recursive:
        for root, dirs, files in os.walk(directory):
            for file in files:
                if any(file.lower().endswith(ext) for ext in audio_extensions):
                    audio_files.append(os.path.join(root, file))
    else:
        for file in os.listdir(directory):
            file_path = os.path.join(directory, file)
            if os.path.isfile(file_path) and any(file.lower().endswith(ext) for ext in audio_extensions):
                audio_files.append(file_path)

    return sorted(audio_files)


class AudioBatchProcessor:
    """Class for batch processing audio files and extracting features."""

    def __init__(self,
                 include_all_spectral: bool = True,
                 include_all_rhythm: bool = True,
                 n_mfcc: int = 20,
                 n_chroma: int = 12):
        """
        Initialize the batch processor.

        Args:
            include_all_spectral: Whether to extract all spectral features
            include_all_rhythm: Whether to extract all rhythm features
            n_mfcc: Number of MFCC coefficients
            n_chroma: Number of chroma bins
        """
        # LOG: Show which extractor is being used
        logger.info(f"Initializing AudioBatchProcessor with extractor: {ComprehensiveCompressedExtractor.__name__}")
        self.extractor = ComprehensiveCompressedExtractor()
        self.include_all_spectral = include_all_spectral
        self.include_all_rhythm = include_all_rhythm
        self.n_mfcc = n_mfcc
        self.n_chroma = n_chroma

    def process_single_file(self, audio_path: str, output_dir: str,
                           include_metadata: bool = True) -> Optional[str]:
        """
        Process a single audio file and save features to JSON.

        Args:
            audio_path: Path to the audio file
            output_dir: Directory to save the JSON file
            include_metadata: Whether to include metadata

        Returns:
            Path to the output JSON file if successful, None otherwise
        """
        try:
            logger.info(f"Processing: {audio_path}")

            # Extract features
            # Select extraction method based on configuration
            if not self.include_all_spectral and not self.include_all_rhythm:
                # Basic-only: extract essential compressed features
                features = self.extractor.extract_essential_features(
                    audio_path=audio_path,
                    compression_level='medium'
                )
            else:
                # Default: extract classification compressed features
                features = self.extractor.extract_classification_features(
                    audio_path=audio_path,
                    compression_level='medium'
                )
            # LOG: Show type and keys of extracted features
            logger.info(f"Extracted features type: {type(features)}")
            if isinstance(features, dict):
                logger.info(f"Feature keys: {list(features.keys())}")
            else:
                logger.info(f"Features: {features}")

            # Create output file path
            audio_name = os.path.splitext(os.path.basename(audio_path))[0]
            output_path = os.path.join(output_dir, f"{audio_name}_features.json")

            # Write features to JSON
            write_features_to_json(features, output_path, audio_path, include_metadata)

            return output_path

        except Exception as e:
            logger.error(f"Failed to process {audio_path}: {e}")
            return None

    def process_directory(self, input_dir: str, output_dir: str,
                         recursive: bool = True, include_metadata: bool = True) -> Dict[str, Any]:
        """
        Process all audio files in a directory.

        Args:
            input_dir: Directory containing audio files
            output_dir: Directory to save JSON files
            recursive: Whether to process subdirectories
            include_metadata: Whether to include metadata

        Returns:
            Dictionary with processing results
        """
        # Find all audio files
        audio_files = find_audio_files(input_dir, recursive)

        if not audio_files:
            logger.warning(f"No audio files found in {input_dir}")
            return {"processed": 0, "failed": 0, "files": []}

        logger.info(f"Found {len(audio_files)} audio files")

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Process files
        results = {"processed": 0, "failed": 0, "files": []}

        for audio_file in audio_files:
            try:
                output_path = self.process_single_file(
                    audio_file, output_dir, include_metadata
                )

                if output_path:
                    results["processed"] += 1
                    results["files"].append({
                        "input": audio_file,
                        "output": output_path,
                        "status": "success"
                    })
                else:
                    results["failed"] += 1
                    results["files"].append({
                        "input": audio_file,
                        "output": None,
                        "status": "failed"
                    })

            except Exception as e:
                logger.error(f"Unexpected error processing {audio_file}: {e}")
                results["failed"] += 1
                results["files"].append({
                    "input": audio_file,
                    "output": None,
                    "status": "error",
                    "error": str(e)
                })

        logger.info(f"Processing complete. Success: {results['processed']}, Failed: {results['failed']}")
        return results


def main():
    """Command-line interface for batch audio processing."""
    parser = argparse.ArgumentParser(
        description="Extract audio features and save to JSON files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single file
  python batch_processor.py file input.wav -o output_dir/

  # Process all audio files in a directory (recursive)
  python batch_processor.py dir /path/to/audio/files -o output_dir/

  # Process only top-level files (non-recursive)
  python batch_processor.py dir /path/to/audio/files -o output_dir/ --no-recursive

  # Exclude comprehensive features for faster processing
  python batch_processor.py dir /path/to/audio/files -o output_dir/ --basic-only
        """
    )

    parser.add_argument(
        'mode',
        choices=['file', 'dir'],
        help='Processing mode: single file or directory'
    )

    parser.add_argument(
        'input',
        help='Input audio file or directory path'
    )

    parser.add_argument(
        '-o', '--output',
        required=True,
        help='Output directory for JSON files'
    )

    parser.add_argument(
        '--no-recursive',
        action='store_true',
        help='Do not process subdirectories recursively (dir mode only)'
    )

    parser.add_argument(
        '--basic-only',
        action='store_true',
        help='Extract only basic features (tempo, mfcc, chroma) for faster processing'
    )

    parser.add_argument(
        '--no-metadata',
        action='store_true',
        help='Do not include metadata in JSON output'
    )

    parser.add_argument(
        '--n-mfcc',
        type=int,
        default=20,
        help='Number of MFCC coefficients (default: 20)'
    )

    parser.add_argument(
        '--n-chroma',
        type=int,
        default=12,
        help='Number of chroma bins (default: 12)'
    )

    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate input
    if not os.path.exists(args.input):
        logger.error(f"Input path does not exist: {args.input}")
        return 1

    if args.mode == 'file' and not os.path.isfile(args.input):
        logger.error(f"Input must be a file when using 'file' mode: {args.input}")
        return 1

    if args.mode == 'dir' and not os.path.isdir(args.input):
        logger.error(f"Input must be a directory when using 'dir' mode: {args.input}")
        return 1

    # Initialize processor
    processor = AudioBatchProcessor(
        include_all_spectral=not args.basic_only,
        include_all_rhythm=not args.basic_only,
        n_mfcc=args.n_mfcc,
        n_chroma=args.n_chroma
    )

    try:
        if args.mode == 'file':
            # Process single file
            output_path = processor.process_single_file(
                args.input,
                args.output,
                include_metadata=not args.no_metadata
            )

            if output_path:
                print(f"Success: Features saved to {output_path}")
                return 0
            else:
                print("Failed to process file")
                return 1

        else:  # dir mode
            # Process directory
            results = processor.process_directory(
                args.input,
                args.output,
                recursive=not args.no_recursive,
                include_metadata=not args.no_metadata
            )

            print(f"\nProcessing Summary:")
            print(f"  Successfully processed: {results['processed']} files")
            print(f"  Failed: {results['failed']} files")

            if args.verbose and results['files']:
                print(f"\nDetailed Results:")
                for file_result in results['files']:
                    status_symbol = "✓" if file_result['status'] == 'success' else "✗"
                    print(f"  {status_symbol} {file_result['input']}")
                    if file_result['status'] == 'success':
                        print(f"    → {file_result['output']}")
                    elif 'error' in file_result:
                        print(f"    Error: {file_result['error']}")

            return 0 if results['failed'] == 0 else 1

    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())