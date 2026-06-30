import os
from firecrawl import Firecrawl
from firecrawl.v2.types import ScrapeOptions
import os
from dotenv import load_dotenv

load_dotenv("C:\Engineering\projects\CreditScoring\config\.env")

class WebSearch:
    def __init__(self):
        self.app = Firecrawl(api_key = os.getenv("FIRECRAWL_API_KEY"))

    def search(self, query: str, limit: int = 10):
        results = self.app.search(
            query=query,
            limit=limit,
            scrape_options=ScrapeOptions(formats=["markdown"])
        )

        if results and hasattr(results, 'web') and results.web:
            for doc in results.web:
                title = getattr(doc, 'title', 'No Title')
                url = getattr(doc, 'url', 'No URL')
                markdown = getattr(doc, 'markdown', 'No Content')

                return (f"Source: {title} ({url})"
                        f"{markdown[:500]}"
                        f"-"*40)
        else:
            return f"No search results found."

    def get_stock_price(self, ticker: str, limit: int = 10):
        return self.search(f"Get a stock price of {ticker}.", limit)

    def get_news_about_company(self, company_name: str, limit: int = 10):
        return self.search(f"All news about {company_name}.", limit)

if __name__ == "__main__":
    search = WebSearch()
    print(search.search(query="Nvidia company stocks."))