"""Dependency-free English review preprocessing using simple text rules.

Sentence boundaries are punctuation (. ! ?) or line breaks. This lightweight
splitter may split abbreviations such as "Dr."; it is not a linguistic model.
"""

import re
from typing import Iterable


class ReviewParser:
    """Split and tokenize reviews; expose stop words for vocabulary discovery."""

    NEGATION_WORDS = frozenset({"not", "no", "never", "neither", "nor", "cannot"})

    STOP_WORDS = frozenset("""
        a an the and or as at by for from in into of on onto to with
        i me my mine we us our ours you your yours he him his she her hers
        it its they them their theirs this that these those
        am is are was were be been being do does did have has had
        having will would shall should can could may might must
        i'm you're he's she's it's we're they're i've you've we've they've
        i'd you'd he'd she'd we'd they'd i'll you'll he'll she'll we'll they'll
        that's there's here's who's what's
    """.split())

    def __init__(self, stop_words: Iterable[str] = STOP_WORDS):
        self.stop_words = frozenset(word.lower() for word in stop_words)

    def split_to_sentences(self, review: str) -> list[str]:
        """Split review text at sentence punctuation or line breaks."""
        if not isinstance(review, str):
            raise TypeError("review must be a string")
        return [
            sentence.strip()
            for sentence in re.split(r'(?<=[.!?])\s+|[\r\n]+', review)
            if sentence.strip()
        ]

    def tokenize(self, sentences: list[str]) -> list[list[str]]:
        """Return lowercase word tokens for each sentence or clause.

        Preserve numbers and contractions (including negations like "isn't").
        Normalize curly apostrophes and discard punctuation.
        """
        return [
            re.findall(r"\b\w+(?:'\w+)*\b", sentence.replace("’", "'").lower())
            for sentence in sentences
        ]

    def sentence_terms(self, sentences: list[str]) -> list[set[str]]:
        """Return whole words and adjacent bigrams separately for each sentence.

        Stop words and negations remain; matching detects mentions, not sentiment.
        """
        return [
            set(tokens) | {a + " " + b for a, b in zip(tokens, tokens[1:])}
            for tokens in self.tokenize(sentences)
        ]

    def review_terms(self, text: str) -> set[str]:
        """Return unique terms without forming bigrams across sentences."""
        return set().union(*self.sentence_terms(self.split_to_sentences(text)))
