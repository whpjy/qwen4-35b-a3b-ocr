"""Detect degenerate generation; never turn a cut response into OCR evidence."""


class ReaderRepetitionError(ValueError):
    pass


def tail_repetition(text, *, min_chars=4000, min_repeats=8, max_unit=256):
    """Find an exact repeated suffix, without normalizing source characters.

    Like the official Hunyuan client, require several thousand generated
    characters before checking. Also cover the blank-line loop seen in our
    failed crop: a long whitespace-only tail is not useful OCR output.
    """
    if len(text)<min_chars:return None
    if len(text)>=1000 and not text[-1000:].strip():
        return {'kind':'whitespace_tail','tail_characters':1000}
    for size in range(1,min(max_unit,len(text)//min_repeats)+1):
        unit=text[-size:]
        if not unit.strip():continue
        if all(text[-size*k:-size*(k-1)]==unit for k in range(2,min_repeats+1)):
            return {'kind':'repeated_suffix','unit_characters':size,'minimum_repeats':min_repeats}
    return None
