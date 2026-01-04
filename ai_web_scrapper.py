import requests
from bs4 import BeautifulSoup
from langchain_ollama import OllamaLLM

# Load the Ollama language model
llm = OllamaLLM(model="mistral")

# Function to scrape a webpage and extract text content
def scrape_webpage(url):
    try:
        print(f"Scraping URL: {url}")
        headers = {
            "User-Agent": "Mozilla/5.0"
        }
        response = requests.get(url, headers=headers)

        if response.status_code != 200:
            return f"Failed to retrieve the webpage. Status code: {response.status_code}"

        #extract text from content
        soup = BeautifulSoup(response.content, 'html.parser')
        paragraphs = soup.find_all('p')
        text_content = "\n".join([para.get_text() for para in paragraphs])

        return text_content[:2000]  # Limit to first 2000 characters for brevity
    except Exception as e:
        return f"An error occurred while scraping the webpage: {str(e)}"


# Function to generate a summary of the scraped content
def summarize_content(content):
    print("Generating summary of the content...")
    prompt = f"Summarize the following content:\n\n{content}\n\nSummary:"
    summary = llm.invoke(prompt)
    return summary

# Get first 2000 characters of scraped content
def get_scraped_content_snippet(content):
    return content[:2000]

# identify some details from scraped content
def extract_details(content):
    print("Extracting details from the content...")
    prompt = f"Extract list of companies mention in the following content:\n\n{content}\n\nDetails:"
    details = llm.invoke(prompt)
    return details

# User input for URL
url = input("Enter the URL of the webpage to scrape: ")
if url:
    scraped_content = scrape_webpage(url)
    if scraped_content.startswith("Failed") or scraped_content.startswith("An error"):
        print(scraped_content)
    else:
        summary = summarize_content(scraped_content)
        print("\nSummary of the webpage content:\n")
        print(summary)
        intialTextSnippet = get_scraped_content_snippet(scraped_content)
        print("\nScraped Content Snippet:\n")
        print(intialTextSnippet)
        details = extract_details(scraped_content)
        print("\nExtracted Details:\n")
        print(details)