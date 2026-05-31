import requests
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NEWS_API_KEY")

def extract_keywords(text):

    words = text.lower().split()

    stop_words = {
        "the", "is", "a", "an", "and",
        "or", "of", "to", "in", "on",
        "for", "with", "that", "this",
        "are", "was", "were"
    }

    keywords = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(keywords[:4])

def verify_article(text):

    query = extract_keywords(text)

    url = (
        "https://newsapi.org/v2/everything?"
        f"q={query}"
        "&language=en"
        "&sortBy=relevancy"
        f"&apiKey={API_KEY}"
    )

    try:

        response = requests.get(url)

        data = response.json()

        articles = data.get("articles", [])

        results = []

        for article in articles[:5]:

            title = article.get("title")

            source = article.get("source", {}).get("name")

            url_link = article.get("url")

            results.append({
                "title": title,
                "source": source,
                "url": url_link
            })

        return results

    except Exception as e:

        print(e)
        return []