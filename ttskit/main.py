#!/usr/bin/env python
import argparse
import logging
import os
import warnings
import numpy as np
import soundfile as sf
import torch
from .tts import generate_full
from .models import build_model
from pydub import AudioSegment
from pydub.playback import play
from rich.progress import Progress
from pathlib import Path

warnings.filterwarnings("ignore")

# os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU usage

# Suppress PyTorch logging
logging.getLogger("torch").setLevel(logging.ERROR)
device = "cuda" if torch.cuda.is_available() else "cpu"

base_dir = Path(__file__).parent

model = build_model(base_dir / "models/tts-model-v0_19-half.pth", device)

defualt_output = os.path.expanduser('~/.cache/ttskit/')

os.makedirs(defualt_output, exist_ok=True)

# Load Voice only once
loaded = False


def combine_temp_files(temp_files, output_filename):
    combined_audio = AudioSegment.empty()
    for temp_file in temp_files:
        audio_chunk = AudioSegment.from_mp3(temp_file)
        combined_audio += audio_chunk
    combined_audio.export(output_filename, format="mp3")


def clean_up_temp_files(temp_files):
    for temp_file in temp_files:
        os.remove(temp_file)


# Function to generate audio for a single chunk
def generate_audio_chunk(text_chunk, voice_name, model, device):
    global loaded
    voicename = voice_name if voice_name else "bm"
    try:
        # if not VOICEPACK:
        VOICEPACK = torch.load(
            f"{os.path.join(base_dir, f'voices/{voicename}.pt')}", weights_only=True
        ).to(device)
        if not loaded:
            print(f"\033[1mLoaded voice: \033[93m{voicename}\033[0m")
            loaded = True
    except FileNotFoundError:
        print(
            f"Error: Voice file '{os.path.join(base_dir, f'voices/{voicename}.pt')
                                  }' not found."
        )
        return None

    try:
        audio, _ = generate_full(model, text_chunk, VOICEPACK, lang=voicename[0])
        if isinstance(audio, torch.Tensor):
            audio = audio.to("cpu")  # Ensure the tensor is on CPU
        elif isinstance(audio, np.ndarray):
            # Convert numpy array to torch tensor
            audio = torch.from_numpy(audio)
        return audio
    except Exception as e:
        print(f"Error generating audio: {e}")
        return None


# Function to chunk text into smaller segments
def chunk_text(text, max_tokens=300, separator=" "):
    words = text.split(separator)
    chunks = []
    current_chunk = ""
    for word in words:
        if len(current_chunk) + len(word) + 1 <= max_tokens:
            current_chunk += word + separator
        else:
            chunks.append(current_chunk.strip())
            current_chunk = word + separator
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks


# Function to save combined audio
def save_combined_audio(filename, tmp_files=None, chunk=None, rate=24000):
    try:
        if chunk is not None:
            # Convert to numpy array before saving
            array_audio = chunk.numpy()  # Convert to numpy array before saving
            sf.write(filename, array_audio, rate, format="mp3")
            print(f"\033[1;96mSave temp:\033[0m {filename}")

        elif tmp_files:
            # Assuming `tmp_files` is a list of filenames
            filename = os.path.abspath(filename)
            tmp_audio_segments = [
                AudioSegment.from_file(tmp_file) for tmp_file in tmp_files
            ]

            # Concatenate all audio segments starting from the second one
            combined_audio = sum(tmp_audio_segments[1:], tmp_audio_segments[0])

            # Export the combined audio to an MP3 file
            combined_audio.export(filename, format="mp3")
            print(f"Combined audio saved to \033[92m{filename}\033[0m")
            return True
        else:
            print("One of tmp_files and chunk is required.")
            return
    except Exception as e:
        raise
        print(e)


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
    if not any((filename.lower().endswith(ext) for ext in ('.wav', '.mp3'))):
        print(
            f"Error: Expected .wav file, got '{os.path.splitext(filename)[1]}'")
        return False

    try:
        # Load and play audio
        audio = AudioSegment.from_mp3(filename)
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


def TTSkit(text, voice, output):
    try:
        # Chunk the text
        chunks = chunk_text(text)

        # Generate audio for each chunk
        audio_chunks = []
        print(f"\n\033[1mChunks: \033[34m{len(chunks)}\033[0m")
        with Progress() as progress:
            task = progress.add_task("[magenta]Converting", total=len(chunks))
            for i, chunk in enumerate(chunks):
                # print(f"Generating audio for chunk {i+1}/{len(chunks)}")
                audio = generate_audio_chunk(chunk, voice, model, device)
                if audio is not None:
                    temp_filename = f"{output[:-4]}-tmp-{i + 1}.mp3"
                    save_combined_audio(chunk=audio, filename=temp_filename)
                    audio_chunks.append(temp_filename)

                progress.update(task, advance=1)

        # Save combined audio
        if audio_chunks:
            save_combined_audio(filename=output, tmp_files=audio_chunks)
        clean_up_temp_files(audio_chunks)
    except Exception as e:
        # raise
        print(e)


def SpeachKit(text, voice, should_play=True, silent=True):
    try:
        # Chunk the text
        chunks = chunk_text(text, 200)

        # Generate audio for each chunk
        for i, chunk in enumerate(chunks):
            # print(f"Generating audio for chunk {i+1}/{len(chunks)}")
            audio = generate_audio_chunk(chunk, voice, model, device)
            if should_play:
                tmp_file = 'tmp-audio-speach.wav'
                array_audio = audio.numpy()  # Convert to numpy array before saving
                sf.write(tmp_file, array_audio, 24000, format="wav")
                play_audio(tmp_file)

    except Exception as e:
        # raise
        print(e)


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
                        help="Input text file to read from.")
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
        help="Voice name to use. Default is bm_george (British Male--George).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=os.path.join(defualt_output, "output.mp3"),
        help="Output file name. Default is output.mp3.",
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

    if not model:
        print("Error: Failed to load the model.")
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
        print(f"An error occurred: \033[31m{e}\033[0m")

# --- Helper Functions ---


def process_text(text, voice, output_file, should_play):
    """Process single text input"""
    if text.strip():
        TTSkit(text, voice, output_file)
        if should_play:
            play_audio(output_file)


def process_file(file_path, voice, output_file, should_play):
    """Process file input (single file or directory)"""
    if os.path.isdir(file_path):
        process_directory(file_path, voice, should_play)
    else:
        text = read_file(file_path)
        if text and text.strip():
            TTSkit(text, voice, output_file)
            if should_play:
                play_audio(output_file)
        else:
            print(
                f"Warning: File '{file_path}' is empty or could not be read.")


def process_directory(directory_path, voice, should_play, max_files=100):
    """Process all text files in a directory"""
    processed = 0
    for txt_file in dir_walk(directory_path):
        text = read_file(txt_file)
        if text and text.strip():
            # Create output filename based on input filename
            base_name = os.path.splitext(os.path.basename(txt_file))[0]
            voice_suffix = voice.split('_')[-1]
            output_file = os.path.join(
                directory_path, f"{base_name}_{voice_suffix}.mp3"
            )
            TTSkit(text, voice, output_file)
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

            SpeachKit(text, voice, should_play)

            if not stream_mode:
                break

        except EOFError:
            print("\nEnd of input reached.")
            break
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            break


if __name__ == "__main__":
    main()
