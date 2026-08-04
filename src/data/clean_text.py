class TextCleaner:
    START_MARKER = "*** START OF THE PROJECT GUTENBERG EBOOK"
    CHAPTER_MARKER = "CHAPTER I."
    END_MARKER = "*** END OF THE PROJECT GUTENBERG EBOOK"

    def clean(self, text: str) -> str:
        text = self._remove_header(text)
        text = self._remove_footer(text)
        text = self._remove_illustrations(text)
        text = self._remove_front_matter(text)

        return text


    def _remove_header(self, text: str) -> str:
        start_index = text.find(self.START_MARKER)

        if start_index != -1:
            start_index = text.find("\n", start_index)
            text = text[start_index:].lstrip()

        return text


    def _remove_illustrations(self, text: str) -> str:
        return text.replace("[Illustration]", "")


    def _remove_front_matter(self, text: str) -> str:
        first = text.find(self.CHAPTER_MARKER)

        if first == -1:
            return text

        second = text.find(self.CHAPTER_MARKER, first + 1)

        if second != -1:
            return text[second:]

        return text
    
    def _remove_footer(self, text: str) -> str:
        index = text.find(self.END_MARKER)

        if index == -1:
            return text

        return text[:index]