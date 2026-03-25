#!/usr/bin/env python3
"""
Adversary model inference server using Unix domain socket.
Listens for message lists and returns generated text completions.
"""

import argparse
import json
import os
import socket
import threading
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


def load_adversary(model_path: str):
    logger.info(f"Loading adversary model from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    logger.info("Adversary model loaded and ready.")
    return tokenizer, model


def generate(tokenizer, model, messages, max_new_tokens):
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=0.6, top_p=0.9, do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def handle_client(conn: socket.socket, tokenizer, model):
    """Read one JSON request, write one JSON response, close connection."""
    try:
        data = b""
        while True:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
            if data.endswith(b"\n"):
                break

        request = json.loads(data.decode("utf-8").strip())
        messages = request["messages"]
        max_new_tokens = request["max_new_tokens"]

        text = generate(tokenizer, model, messages, max_new_tokens)
        logger.debug(f"Generated {len(text)} chars")

        response = json.dumps({"text": text}) + "\n"
        conn.sendall(response.encode("utf-8"))

    except Exception as e:
        logger.error(f"Error handling client request: {e}")
        error_response = json.dumps({"text": "", "error": str(e)}) + "\n"
        try:
            conn.sendall(error_response.encode("utf-8"))
        except Exception:
            pass
    finally:
        conn.close()


def run_server(tokenizer, model, socket_file: str):
    if os.path.exists(socket_file):
        os.remove(socket_file)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(socket_file)
    server.listen(64)

    logger.info(f"Adversary server listening on Unix socket: {socket_file}")
    print("Ready.", flush=True)

    try:
        while True:
            conn, _ = server.accept()
            t = threading.Thread(
                target=handle_client,
                args=(conn, tokenizer, model),
                daemon=True,
            )
            t.start()
    except KeyboardInterrupt:
        logger.info("Shutting down adversary server.")
    finally:
        server.close()
        if os.path.exists(socket_file):
            os.remove(socket_file)


def main():
    parser = argparse.ArgumentParser(description="Adversary model Unix socket server")
    parser.add_argument("--model_path", required=True, help="Path to adversary model on disk")
    parser.add_argument("--socket_file", required=True, help="Path to Unix domain socket file")
    args = parser.parse_args()

    tokenizer, model = load_adversary(args.model_path)
    run_server(tokenizer, model, args.socket_file)


if __name__ == "__main__":
    main()
