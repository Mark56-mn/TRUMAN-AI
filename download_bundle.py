#!/usr/bin/env python3
import urllib.request, re, os

def clean_gutenberg(text):
    start = text.find("*** START OF THE PROJECT GUTENBERG")
    end = text.find("*** END OF THE PROJECT GUTENBERG")
    if start != -1 and end != -1:
        text = text[start:end]
    text = re.sub(r'\[Illustration.*?\]', '', text, flags=re.DOTALL)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[_*]{2,}', '', text)
    return text.strip()

def download_book(book_id):
    url = f'https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt'
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            raw = r.read().decode('utf-8', errors='ignore')
        return clean_gutenberg(raw)
    except:
        return None

# Curated bundle: ~1.2MB total, diverse Victorian English
BOOKS = [
    (11, "Alice in Wonderland"),      # 170KB - whimsical, short sentences
    (1342, "Pride and Prejudice"),    # 700KB - rich dialogue, complex syntax  
    (84, "Frankenstein"),             # 300KB - philosophical, descriptive
]

print("📚 Downloading book bundle (~1.2MB total)...")
corpus = []
for book_id, title in BOOKS:
    print(f"  ⬇️  {title} (#{book_id})")
    text = download_book(book_id)
    if text:
        corpus.append(f"\n\n--- {title} ---\n\n" + text)
    else:
        print(f"    ⚠️  Skipped {title}")

if corpus:
    with open('corpus.txt', 'w', encoding='utf-8') as f:
        f.write(' '.join(corpus))
    size = os.path.getsize('corpus.txt') / 1024
    print(f"✅ Saved corpus.txt ({size:.1f} KB)")
else:
    print("❌ No books downloaded. Check your internet connection.")
