#!/usr/bin/env python
import argparse
import os
import warnings
import time
import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm
from pydub import AudioSegment
from pydub.playback import play
# from rich.progress import Progress
from threading import Lock
from pathlib import Path

from .config import *
from .multiprocessor import Generator
from .tts_utils.generator import generate_full, ONNXWrapper


warnings.filterwarnings("ignore")


class ThreadLockGenerator:
    def __init__(self, max_workers=None):
        self.max_workers = max_workers or (os.cpu_count() - 1)
        self.voicepack_cache = {}
        self.lock = Lock()
        self.session = load_session()

    def load_voicepack(self, voice_name):
        """Thread-safe voicepack loader"""
        if voice_name not in self.voicepack_cache:
            path = os.path.join(base_dir, f'voices/{voice_name}.pt')
            self.voicepack_cache[voice_name] = torch.load(
                path, map_location="cpu", weights_only=True
            )
            print(f"\033[1mLoaded voice: \033[93m{voice_name}\033[0m")
        return self.voicepack_cache[voice_name]

    def generate_audio_chunk(self, text_chunk, voicepack, device, lang="a"):
        """Generate audio for a single chunk using ONNX"""

        wrapper = ONNXWrapper(self.session, voicepack,
                              device=device, lang=lang)
        audio_output, _ = wrapper(text_chunk)
        return torch.from_numpy(audio_output) if isinstance(audio_output, np.ndarray) else audio_output

    def chunk_text(self, text, max_tokens=300, separator=" "):
        """Split text into manageable chunks"""
        words = text.split(separator)
        chunks, current = [], ""
        for word in words:
            if len(current) + len(word) + 1 <= max_tokens:
                current += word + separator
            else:
                chunks.append(current.strip())
                current = word + separator
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def TTSfy(self, text, voice, output):
        """Parallel TTS generation with chunk merging"""
        chunks = self.chunk_text(text, 300)
        tmp_files = []

        # print(f"\n\033[1mChunks: \033[34m{len(chunks)}\033[0m")

        voicepack = self.load_voicepack(voice)

        pbar = tqdm(chunks, desc="Chunk", leave=False)

        for i, chunk in enumerate(pbar, start=1):

            try:
                audio = self.generate_audio_chunk(chunk, voicepack, "cpu", voice[0])
                tmp_name = f"{output.split('.')[0]}-tmp-{i}.wav"
                save_audio(chunk=audio, filename=tmp_name)
                tmp_files.append(tmp_name)
            except Exception as e:
                print(f"❌ Error in chunk {i}: {e}")

        if tmp_files:
            if len(tmp_files) < 1:
                Path(tmp_files[0]).rename(output)
            else:
                combine_temp_files(temp_files=tmp_files, output_filename=output)
                clean_up_temp_files(tmp_files)

    def Stream(self, text, voice, should_play=True):
        """Streaming mode (sequential)"""
        for chunk in self.chunk_text(text, 300):
            audio = self.generate_audio_chunk(chunk, voice, "cpu")
            if audio is not None:
                arr = audio.numpy() if isinstance(audio, torch.Tensor) else audio
                sf.write("tmp.wav", arr, 24000)
                if should_play:
                    play_audio("tmp.wav")

    def run_benchmark(self):
        tokens = np.random.randint(0, 100, size=(1, 120), dtype=np.int64)
        style = np.random.randn(1, 256).astype(np.float32)
        speed = np.array([1.0], dtype=np.float32)

        inputs = {"tokens": tokens, "style": style, "speed": speed}
        for _ in range(3):
            self.session.run(None, inputs)
        start = time.time()
        for _ in range(20):
            self.session.run(None, inputs)
        end = time.time()
        print(f"✅ Avg Inference Time: {(end-start)/20:.4f}s")


def combine_temp_files(temp_files, output_filename):
    combined_audio = AudioSegment.empty()
    for temp_file in temp_files:
        audio_chunk = AudioSegment.from_wav(temp_file)
        combined_audio += audio_chunk
    combined_audio.export(output_filename, format="wav")
    print(f" Combined audio saved to \033[92m{output_filename}\033[0m")


def clean_up_temp_files(temp_files):
    for temp_file in temp_files:
        os.remove(temp_file)


# Function to walk through directory and find txt files


def dir_walk(dir_path):
    txt_files = [
        os.path.abspath(os.path.join(dir_path, file))
        for file in os.listdir(os.path.abspath(dir_path))
        if file.endswith("txt")
    ]
    if not txt_files:
        raise ValueError("No text files found in the directory.")
    return txt_files

# Function to read file content


def read_file(file_path):
    try:
        with open(file_path, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"Error: File '{file_path}' does not exist.")
        return None
    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return None

# Main function


def main():
    parser = argparse.ArgumentParser(
        description="Generate and play audio using Kokoro TTS."
    )
    parser.add_argument(
        "-t", "--text", type=str, help="Input text to convert to speech."
    )
    parser.add_argument("-f", "--file", type=str,
                        help="Input text file/dir/folder to read from.")
    parser.add_argument(
        "-v",
        "--voice",
        type=str,
        choices=[
            "af_bella", "af_sarah", "am_adam", "am_michael",
            "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
            "af_nicole", "af_sky"
        ],
        default="bm_george",
        help="Voice name to use. Default is.",
    )
    parser.add_argument(
        "-O",
        "--output",
        type=str,
        default=os.path.join(defualt_output, "output.wav"),
        help="Output file name. Default is output.wav.",
    )
    parser.add_argument(
        "-s",
        "--stream",
        action="store_true",
        help="Await for another input on completion.",
    )
    parser.add_argument(
        "-p", "--play", action="store_true", help="Play the audio on completion."
    )
    args = parser.parse_args()

    if not ort_session:
        print("Error: Failed to load the ONNX model.")
        return

    try:
        # Handle different input modes
        if args.text:
            process_text(args.text, args.voice, args.output, args.play)

        elif args.file:
            process_file(args.file, args.voice, args.output, args.play)

        else:
            run_interactive_mode(args.voice, args.output,
                                 args.play, args.stream)

    except KeyboardInterrupt:
        print("\nQuit!")
        exit(0)
    except Exception as e:
        raise
        print(f"An error occurred: \033[31m{e}\033[0m")

# --- Helper Functions ---


def process_text(text, voice, output_file, should_play):
    """Process single text input"""
    if text.strip():
        ThreadLockGenerator().TTSfy(text, voice, output_file)
        if should_play:
            play_audio(output_file)


def process_file(file_path, voice, output_file, should_play):
    """Process file input (single file or directory)"""
    if os.path.isdir(file_path):
        process_directory(file_path, voice, should_play)
    else:
        text = read_file(file_path)
        if text and text.strip():
            ThreadLockGenerator().TTSfy(text, voice, output_file)
            if should_play:
                play_audio(output_file)
        else:
            print(
                f"Warning: File '{file_path}' is empty or could not be read.")


def process_directory(directory_path, voice, should_play, max_files=100):
    """Process all text files in a directory"""
    processed = 0
    for txt_file in tqdm(dir_walk(directory_path), desc="Progress:", leave=False):
        # Create output filename based on input filename
        base_name = os.path.splitext(os.path.basename(txt_file))[0]
        output_file = os.path.join(
                directory_path, f"{base_name}.wav"
            )

        if os.path.exists(output_file):
            print(f"SKIP: \033[33m{txt_file}\033[0m")
            continue

        text = read_file(txt_file)
        print(f"File \033[32m{txt_file}\033[0m")
        if text and text.strip():
            # voice_suffix = voice.split('_')[-1]
            ThreadLockGenerator().TTSfy(text, voice, output_file)
            if should_play:
                play_audio(output_file)
        processed += 1


def run_interactive_mode(voice, output_file, should_play=True, stream_mode=True):
    """Run in interactive input mode"""
    while True:
        try:
            text = input(
                "Enter text to convert to speech (or 'exit' to quit): ").strip()

            if text.lower() == 'exit':
                break

            if not text:
                continue

            ThreadLockGenerator().Stream(text, voice, should_play)

            if not stream_mode:
                break

        except EOFError:
            print("\nEnd of input reached.")
            break
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            break


def save_audio(filename, chunk=None, rate=24000):
    """Function to save combined audio"""
    try:
        if chunk is not None:
            # Convert to numpy array before saving
            if isinstance(chunk, torch.Tensor):
                array_audio = chunk.numpy()
            else:
                array_audio = chunk
            sf.write(filename, array_audio, rate, format="wav")
            # print(f"\033[1;96mSave temp:\033[0m {filename}")

            return True
        else:
            print("One of tmp_files and chunk is required.")
            return
    except Exception as e:
        raise
        print(f"Error saving audio: {e}")


def play_audio(filename: str) -> bool:
    """
    Play an audio file with error handling and resource management.

    Args:
        filename (str): Path to the .wav file to play

    Returns:
        bool: True if audio played successfully, False otherwise
    """
    # Early return for non-existent files
    if not os.path.exists(filename):
        print(f"Error: File '{filename}' does not exist.")
        return False

    # Check file extension
    if not any((filename.lower().endswith(ext) for ext in ('.wav', '.wav'))):
        print(
            f"Error: Expected .wav file, got '{os.path.splitext(filename)[1]}'")
        return False

    try:
        # Load and play audio
        audio = AudioSegment.from_wav(filename)
        play(audio)
        return True

    except FileNotFoundError:
        print(f"Error: File '{filename}' was not found.")
        return False
    except PermissionError:
        print(f"Error: Permission denied to access '{filename}'.")
        return False
    except Exception as e:
        print(f"Error playing audio '{filename}': {e}")
        return False


if __name__ == "__main__":
    main()
