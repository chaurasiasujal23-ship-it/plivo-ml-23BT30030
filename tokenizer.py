import os
import json

class CharByteFallbackTokenizer:
    def __init__(self, vocab_file=None):
        # 0-255 are reserved for raw byte values (the byte-fallback)
        self.byte_vocab_size = 256
        self.vocab_file = vocab_file or os.path.join(os.path.dirname(__file__), "vocab.json")
        
        # Load or initialize character vocabulary
        if os.path.exists(self.vocab_file):
            with open(self.vocab_file, "r", encoding="utf-8") as f:
                self.custom_chars = json.load(f)
        else:
            self.custom_chars = []
            
        self._rebuild_maps()

    def _rebuild_maps(self):
        # Map characters to IDs starting from index 256
        self.char_to_id = {char: idx + self.byte_vocab_size for idx, char in enumerate(self.custom_chars)}
        self.id_to_char = {idx + self.byte_vocab_size: char for idx, char in enumerate(self.custom_chars)}
        self.vocab_size = self.byte_vocab_size + len(self.custom_chars)

    def train(self, text, max_vocab_size=1000):
        """Finds the most common characters (including Hindi) to add to our vocab."""
        from collections import Counter
        # Count all characters in the text
        counts = Counter(text)
        
        # Sort by frequency and take the top ones (leaving room under max_vocab_size)
        capacity = max_vocab_size - self.byte_vocab_size
        most_common = [char for char, _ in counts.most_common(capacity)]
        
        self.custom_chars = most_common
        self._rebuild_maps()
        
        # Save the vocabulary to disk so evaluate.py can load it
        with open(self.vocab_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_chars, f, ensure_ascii=False)
        print(f"Tokenizer trained! New Vocab Size: {self.vocab_size} (Added {len(self.custom_chars)} custom characters)")

    def encode(self, text):
        ids = []
        i = 0
        n = len(text)
        while i < n:
            char = text[i]
            if char in self.char_to_id:
                ids.append(self.char_to_id[char])
                i += 1
            else:
                # Fallback: encode the single character as raw UTF-8 bytes
                fallback_bytes = char.encode("utf-8")
                for b in fallback_bytes:
                    ids.append(b)
                i += 1
        return ids

    def decode(self, ids):
        byte_stream = bytearray()
        for token_id in ids:
            if token_id < self.byte_vocab_size:
                # Append raw byte
                byte_stream.append(token_id)
            else:
                # Decode character, encode back to UTF-8 to append to the byte stream safely
                char = self.id_to_char.get(token_id, "")
                byte_stream.extend(char.encode("utf-8"))
        return byte_stream.decode("utf-8", errors="replace")


def load(path=None):
    """Return the tokenizer used by evaluate.py."""
    return CharByteFallbackTokenizer()