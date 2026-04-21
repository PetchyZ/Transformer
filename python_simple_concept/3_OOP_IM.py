class TextAnalyzer:
    """
    Analyze text and provide word statistics.
    """

    def __init__(self, text: str) -> None:
        self.text = text.lower()
        self._frequency = self._tokenize()

    def _tokenize(self) -> dict[str, int]:
        result = {}
        word = ""

        for char in self.text + " ":
            if char.isalnum() or char in "-'":
                word += char
            else:
                if word:
                    result[word] = result.get(word, 0) + 1
                    word = ""
        return result

    def word_count(self) -> int:
        return sum(self._frequency.values())

    def unique_words(self) -> int:
        return len(self._frequency)

    def most_common(self, n: int) -> list[tuple[str, int]]:
        return sorted(
            self._frequency.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]
    
text1 = "Hello world hello"
t1 = TextAnalyzer(text1)
print(t1.word_count())
print(t1.unique_words())
print(t1.most_common(1))