import os
import time
import torch
import sf2
import tempfile
import shutil
import numpy as np
import soundfile as sf
import onnxruntime as ort
from multiprocessing import Process, Queue, cpu_count
from .config import *
from .tts_utils.generator import ONNXWrapper


# ------------- Worker Logic -----------------
def worker_main(task_queue: Queue, result_queue: Queue, voice_name: str, device: str):
    # Each worker has its own ONNX session
    ort_sess = ort.InferenceSession(
        onnx_model_path, providers=["CPUExecutionProvider"])

    # Load voicepack once
    voice_path = base_dir / f"voices/{voice_name}.pt"
    voicepack = torch.load(voice_path, map_location='cpu', weights_only=True)

    while True:
        task = task_queue.get()
        if task == "STOP":
            break
        chunk_text, tmp_file = task
        try:
            wrapper = ONNXWrapper(
                ort_session=ort_sess, voicepack=voicepack, device=device, lang=voice_name[0])
            audio_out, _ = wrapper(chunk_text)

            if isinstance(audio_out, np.ndarray):
                audio_tensor = torch.from_numpy(audio_out)
            else:
                audio_tensor = audio_out

            sf.write(tmp_file, audio_tensor.numpy(), 24000, format="wav")
            result_queue.put(tmp_file)

        except Exception as e:
            print(f"[Worker Error] {e}")
            result_queue.put(None)


# ------------- Master Logic -----------------
class Generator:
    def __init__(self, num_workers=None, device="cpu"):
        self.num_workers = num_workers or max(1, cpu_count() - 1)
        self.device = device

    def chunk_text(self, text, max_tokens=200, separator=" "):
        words = text.split(separator)
        chunks, current = [], ""
        for w in words:
            if len(current) + len(w) + 1 <= max_tokens:
                current += w + separator
            else:
                chunks.append(current.strip())
                current = w + separator
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def generate(self, text, voice, output_file):
        task_q, result_q = Queue(), Queue()
        workers = []

        # Start workers
        for _ in range(self.num_workers):
            p = Process(target=worker_main, args=(
                task_q, result_q, voice, self.device))
            p.start()
            workers.append(p)

        # Dispatch chunks
        tmp_files = []
        for i, chunk in enumerate(self.chunk_text(text)):
            tmp_file = f"{output_file}-part-{i+1}.wav"
            tmp_files.append(tmp_file)
            task_q.put((chunk, tmp_file))

        # Collect results
        received = 0
        while received < len(tmp_files):
            res = result_q.get()
            if res:
                print(f"[✓] Completed: {res}")
            else:
                print("[✗] Failed chunk")
            received += 1

        # Stop workers
        for _ in workers:
            task_q.put("STOP")
        for p in workers:
            p.join()

        # Merge audio
        self.merge_audio(tmp_files, output_file)

        # Cleanup temp files
        for f in tmp_files:
            os.remove(f)

    def merge_audio(self, tmp_files, output_file):
        all_audio = []
        for f in tmp_files:
            data, sr = sf.read(f)
            all_audio.append(data)
        final = np.concatenate(all_audio, axis=0)
        sf.write(output_file, final, 24000)
        print(f"[✔] Saved final audio to {output_file}")


if __name__ == "__main__":
    gen = Generator(num_workers=4)
    text = "Hello there. This is a sample text that will be split into chunks and processed in parallel."
    gen.generate(text, voice="bm_george", output_file="speech.wav")
