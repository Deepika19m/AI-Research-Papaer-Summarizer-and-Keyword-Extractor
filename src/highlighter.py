from nltk.tokenize import sent_tokenize

def highlight_important_sentences(text, keywords, num_sentences=2):
    """Return important sentences scored by keyword relevance and length."""

    sentences = sent_tokenize(text)

    if not sentences:
        return []

    scored = []
    for sent in sentences:
        sent = sent.strip()
        word_count = len(sent.split())
        # skip too short or too long sentences
        if word_count < 8 or word_count > 60:
            continue
        kw_score = sum(1 for kw in keywords if kw.lower() in sent.lower())
        # boost score by sentence length (normalized) to prefer informative sentences
        length_bonus = min(word_count / 20.0, 1.5)
        scored.append((sent, kw_score * length_bonus))

    ranked = sorted(scored, key=lambda x: x[1], reverse=True)

    # deduplicate similar sentences
    seen, result = set(), []
    for sent, _ in ranked:
        key = sent[:40]
        if key not in seen:
            seen.add(key)
            result.append(sent)
        if len(result) == num_sentences:
            break

    return result