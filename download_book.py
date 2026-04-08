#!/usr/bin/env python3
import urllib.request, re, sys

def clean_gutenberg(text):
    # Remove Project Gutenberg header/footer
    start = text.find("*** START OF THE PROJECT GUTENBERG")
    end = text.find("*** END OF THE PROJECT GUTENBERG")
    if start != -1 and end != -1:
        text = text[start:end]
    # Remove illustration markers, chapter headers, excessive newlines
    text = re.sub(r'\[Illustration.*?\]', '', text, flags=re.DOTALL)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[_*]{2,}', '', text)  # Remove emphasis markers
    return text.strip()

def download(book_id, output='corpus.txt'):
    url = f'https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt'
    print(f"⬇️  Downloading book #{book_id} from {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read().decode('utf-8', errors='ignore')
        cleaned = clean_gutenberg(raw)
        with open(output, 'w', encoding='utf-8') as f:
            f.write(cleaned)
        size = len(cleaned.encode('utf-8')) / 1024
        print(f"✅ Saved {output} ({size:.1f} KB) - {len(cleaned.split()):,} words")
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Book IDs: 11=Alice(170KB), 1342=Pride&Prejudice(700KB), 1661=Sherlock(500KB), 84=Frankenstein(300KB)
    book_id = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    download(book_id)
