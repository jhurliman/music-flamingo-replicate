"""
Cog Predictor for Music Flamingo - Advanced Music Understanding Model.

Music Flamingo is NVIDIA's state-of-the-art Large Audio-Language Model (LALM)
designed specifically for music understanding, featuring:
- Deep music understanding across songs and instrumentals
- Theory-aware captions and Q&A (harmony, structure, timbre, lyrics)
- Chain-of-thought reasoning
- Long-form song reasoning over full-length audio
"""

from typing import Optional

import torch
from cog import BasePredictor, Input, Path as CogPath


class Predictor(BasePredictor):
    def setup(self):
        """Load the Music Flamingo model into memory."""
        print("Loading Music Flamingo model...")

        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

        self.model_id = "nvidia/music-flamingo-hf"

        # Determine dtype based on GPU capability
        if torch.cuda.is_available():
            # Use bfloat16 for Ampere+ GPUs (A100, H100)
            self.device = "cuda"
            self.dtype = torch.bfloat16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        print(f"Using device: {self.device}, dtype: {self.dtype}")

        # Load processor and model
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )

        print("Music Flamingo loaded successfully!")

    def predict(
        self,
        audio: CogPath = Input(
            description="Audio file to analyze (WAV, MP3, FLAC). Max ~10 minutes."
        ),
        prompt: str = Input(
            default="Describe this track in full detail - tell me the genre, tempo, and key, then dive into the instruments, production style, and overall mood it creates.",
            description="Question or instruction about the audio."
        ),
        max_new_tokens: int = Input(
            default=1024,
            ge=64,
            le=2048,
            description="Maximum number of tokens to generate."
        ),
        temperature: float = Input(
            default=0.7,
            ge=0.0,
            le=1.5,
            description="Sampling temperature. Higher = more creative, lower = more focused."
        ),
        do_sample: bool = Input(
            default=True,
            description="Whether to use sampling (True) or greedy decoding (False)."
        ),
    ) -> str:
        """Analyze music using Music Flamingo."""

        print(f"Processing audio: {audio}")
        print(f"Prompt: {prompt[:100]}...")

        # Build conversation format
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio", "path": str(audio)},
                ],
            }
        ]

        # Process inputs
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        ).to(self.model.device)

        # Generate response
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature if do_sample else None,
            "top_p": 0.9 if do_sample else None,
        }
        # Remove None values
        generate_kwargs = {k: v for k, v in generate_kwargs.items() if v is not None}

        print("Generating response...")
        outputs = self.model.generate(**inputs, **generate_kwargs)

        # Decode only the generated tokens (not the input)
        generated_tokens = outputs[:, inputs["input_ids"].shape[1]:]
        response = self.processor.batch_decode(generated_tokens, skip_special_tokens=True)[0]

        print(f"Generated {len(generated_tokens[0])} tokens")

        return response
