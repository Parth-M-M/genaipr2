"""Task 2: Terminal multi-turn chatbot demonstrating statelessness, history trimming, and streaming TTFT.

Usage:
    python terminal_chat.py --provider gemini --max-turns 4 --stream
"""

from __future__ import annotations

import argparse

from llm_client import ChatResult, LLMClientError, chat, stream_chat_with_stats


def trim_history(messages: list[dict[str, str]], max_turns: int) -> list[dict[str, str]]:
    """Keep system message plus the last `max_turns` user/assistant pairs."""
    if not messages:
        return []
    system_msgs = [m for m in messages if m["role"] == "system"]
    convo = [m for m in messages if m["role"] != "system"]
    keep = max(1, max_turns) * 2
    return system_msgs + convo[-keep:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn terminal chatbot (Task 2)")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "groq", "openai"])
    parser.add_argument("--max-turns", type=int, default=4, help="Keep last N user+assistant turns")
    parser.add_argument("--stream", action="store_true", help="Stream tokens and print TTFT vs total time")
    args = parser.parse_args()

    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You are a concise, helpful study buddy for a Generative AI student."}
    ]
    print(f"Started chat on '{args.provider}' (max_turns={args.max_turns}, stream={args.stream}). Type 'exit' to quit.")
    print("Tip: Type '/stateless' to send one isolated prompt without history and verify the model forgets prior turns.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_text or user_text.lower() in {"exit", "quit"}:
            break

        if user_text.lower() == "/stateless":
            isolated = [{"role": "user", "content": "What was my previous question or name? Answer in one short sentence."}]
            try:
                res = chat(args.provider, isolated, stream=False, tool="terminal_stateless_demo")
                assert isinstance(res, ChatResult)
                print(f"[Stateless test] Assistant: {res.content}")
                print(f"  (tokens={res.total_tokens}, latency={res.latency_sec:.2f}s)\n")
            except LLMClientError as exc:
                print(f"Error: {exc}\n")
            continue

        messages.append({"role": "user", "content": user_text})
        trimmed = trim_history(messages, args.max_turns)

        try:
            if args.stream:
                gen, stats = stream_chat_with_stats(args.provider, trimmed, tool="terminal_chat_stream")
                print("Assistant: ", end="", flush=True)
                full_chunks = []
                for chunk in gen:
                    print(chunk, end="", flush=True)
                    full_chunks.append(chunk)
                reply = "".join(full_chunks)
                print(
                    f"\n  [TTFT={stats.get('ttft_sec', 0):.2f}s | total={stats.get('latency_sec', 0):.2f}s | "
                    f"in={stats.get('input_tokens', 0)} out={stats.get('output_tokens', 0)}]\n"
                )
            else:
                res = chat(args.provider, trimmed, stream=False, tool="terminal_chat")
                assert isinstance(res, ChatResult)
                reply = res.content
                print(f"Assistant: {reply}")
                print(f"  [latency={res.latency_sec:.2f}s | in={res.input_tokens} out={res.output_tokens}]\n")

            messages.append({"role": "assistant", "content": reply})
        except LLMClientError as exc:
            print(f"Error: {exc}\n")
            messages.pop()


if __name__ == "__main__":
    main()
