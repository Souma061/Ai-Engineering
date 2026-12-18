import os
import urllib.request

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def extract_text(source_file="input.txt", output_file="inputs.txt"):
    """Download Tiny Shakespeare if missing and write its text to output_file."""
    if not os.path.exists(source_file):
        urllib.request.urlretrieve(SHAKESPEARE_URL, source_file)

    with open(source_file, "r", encoding="utf-8") as f:
        text = f.read()

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Extracted {len(text)} characters into {output_file}")
    return text


if __name__ == "__main__":
    extract_text()

    with open(source_file, "r", encoding="utf-8") as f:
        text = f.read()

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Extracted {len(text)} characters into {output_file}")
    return text


if __name__ == "__main__":
    extract_text()

