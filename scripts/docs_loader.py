import os
import requests
from bs4 import BeautifulSoup


def fetch_and_clean(url: str) -> str:
    """
    Fetches a webpage and returns cleaned visible text.
    Removes navigation, code formatting, and scripts.
    """
    print(f"Fetching: {url}")
    response = requests.get(url, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove non-text elements
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return cleaned


def save_text(text: str, filename: str):
    """Saves cleaned text to a file in data/docs_clean/"""
    os.makedirs("data/docs_clean", exist_ok=True)
    path = os.path.join("data/docs_clean", filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved {filename} ({len(text.split())} words)")


def collect_docs():
    """
    Downloads and saves selected pages from official docs.
    Will be added and edited to be expanded.
    """
    docs_sources = {
        "python_docs.txt": [
            "https://docs.python.org/3/tutorial/index.html",
            "https://docs.python.org/3/library/functions.html"
        ],
        "flask_docs.txt": [
            "https://flask.palletsprojects.com/en/stable/quickstart/",
            "https://flask.palletsprojects.com/en/stable/api/"
        ],
        "js_docs.txt": [
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide",
            "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference"
        ]
    }

    for filename, urls in docs_sources.items():
        combined_text = ""
        for url in urls:
            try:
                combined_text += fetch_and_clean(url) + "\n\n"
            except Exception as e:
                print(f"Failed to fetch {url}: {e}")
        save_text(combined_text, filename)


if __name__ == "__main__":
    collect_docs()