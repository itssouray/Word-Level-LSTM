
import re

class Tokenizer:
    TOKEN_PATTERN = re.compile(
        r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*|[^\w\s]"
    )

    def tokenize(self, text: str) -> list[str]:
        return self.TOKEN_PATTERN.findall(text)